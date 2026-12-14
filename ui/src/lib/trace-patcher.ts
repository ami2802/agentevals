import type {
  Trace,
  Span,
  Invocation,
  ParsedTraceFile,
  SpanEditMapping,
  SpanLocationRef,
  ToolCall,
  ToolResponse,
} from './types';
import { USER_ROLES, ASSISTANT_ROLES } from './trace-helpers';

interface RawAttr {
  key: string;
  value?: { stringValue?: string };
}

interface RawTag {
  key: string;
  value?: unknown;
}

interface RawSpan {
  name?: string;
  operationName?: string;
  spanId?: string;
  spanID?: string;
  attributes?: RawAttr[];
  events?: { attributes?: RawAttr[] }[];
  tags?: RawTag[];
}

interface RawScopeSpans {
  spans?: RawSpan[];
}

interface RawOtlp {
  spanId?: string;
  resourceSpans?: { scopeSpans?: RawScopeSpans[]; instrumentationLibrarySpans?: RawScopeSpans[] }[];
  batches?: { scopeSpans?: RawScopeSpans[]; instrumentationLibrarySpans?: RawScopeSpans[] }[];
}

const ADK_REQUEST_KEY = 'gcp.vertex.agent.llm_request';
const ADK_RESPONSE_KEY = 'gcp.vertex.agent.llm_response';
const ADK_TOOL_ARGS_KEY = 'gcp.vertex.agent.tool_call_args';
const ADK_TOOL_RESPONSE_KEY = 'gcp.vertex.agent.tool_response';
const TOOL_NAME_KEY = 'gen_ai.tool.name';
const TOOL_CALL_ID_KEY = 'gen_ai.tool.call.id';
const TOOL_ARGS_KEY = 'gen_ai.tool.call.arguments';
const TOOL_RESULT_KEY = 'gen_ai.tool.call.result';
const TOOL_SPAN_PREFIX = 'execute_tool ';

/**
 * Parse a trace file so its message attributes can be patched in place.
 *
 * Accepts Jaeger JSON, an OTLP/JSON document (``resourceSpans``), and JSONL whose lines are OTLP
 * export requests (the Collector file exporter, live session exports) or bare OTLP spans. Every
 * raw span object is indexed by span id, so patches edit the original structure.
 */
export function parseTraceFileForEditing(content: string, fileName: string): ParsedTraceFile {
  const trimmed = content.trim();
  const spanIndex = new Map<string, SpanLocationRef>();

  const whole = parseJson(trimmed);
  const jaeger = whole as { data?: { spans?: RawSpan[] }[] } | undefined;

  if (jaeger && typeof jaeger === 'object' && !Array.isArray(jaeger) && Array.isArray(jaeger.data)) {
    for (const trace of jaeger.data) {
      for (const span of trace.spans || []) {
        if (span.spanID) spanIndex.set(span.spanID, { raw: span });
      }
    }
    return { format: 'jaeger', fileName, rawData: whole, spanIndex };
  }

  if (whole !== undefined) {
    indexOtlp(whole as RawOtlp, spanIndex);
    return { format: 'otlp-json', fileName, rawData: whole, spanIndex };
  }

  const lines = trimmed.split('\n').filter(l => l.trim()).map(line => JSON.parse(line) as RawOtlp);
  lines.forEach(line => indexOtlp(line, spanIndex));
  return { format: 'otlp-jsonl', fileName, rawData: lines, spanIndex };
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

function indexOtlp(value: RawOtlp | null, spanIndex: Map<string, SpanLocationRef>): void {
  if (!value || typeof value !== 'object') return;
  const resources = value.resourceSpans || value.batches;
  if (Array.isArray(resources)) {
    for (const rs of resources) {
      for (const ss of rs.scopeSpans || rs.instrumentationLibrarySpans || []) {
        for (const span of ss.spans || []) {
          if (span.spanId) spanIndex.set(span.spanId, { raw: span });
        }
      }
    }
  } else if (value.spanId) {
    spanIndex.set(value.spanId, { raw: value });
  }
}

const MESSAGE_KEYS = {
  user: ['gen_ai.input.messages', 'gen_ai.prompt', 'gen_ai.request.messages'],
  response: ['gen_ai.output.messages', 'gen_ai.completion', 'gen_ai.response.messages'],
};
const INDEXED_PREFIX = { user: 'gen_ai.prompt.', response: 'gen_ai.completion.' };

type Field = 'user' | 'response';

function isModelCall(span: Span): boolean {
  return (
    !!span.tags[ADK_REQUEST_KEY] ||
    !!span.tags[ADK_RESPONSE_KEY] ||
    [...MESSAGE_KEYS.user, ...MESSAGE_KEYS.response].some(key => !!span.tags[key]) ||
    span.tags['gen_ai.prompt.0.content'] !== undefined ||
    span.tags['gen_ai.completion.0.content'] !== undefined
  );
}

/** Messages on the span itself win over its model calls, as in the backend. */
function carries(span: Span, field: Field): boolean {
  return span.tags[MESSAGE_KEYS[field][0]] !== undefined;
}

/**
 * Edit targets for every span that can anchor a turn, keyed by span id (the ``invocationId``
 * the backend reports). A span's target is the first and last innermost model call in its
 * subtree: like the backend, a wrapper call defers to the provider call inside it, so agent,
 * workflow and bare root anchors all edit the content the backend reads.
 */
export function buildEditMappings(traces: Trace[]): SpanEditMapping[] {
  const mappings: SpanEditMapping[] = [];

  for (const trace of traces) {
    const range = new Map<string, { first: Span; last: Span }>();
    const order: Span[] = [];
    const stack: Span[] = [...trace.rootSpans];
    while (stack.length > 0) {
      const span = stack.pop()!;
      order.push(span);
      stack.push(...span.children);
    }
    for (let i = order.length - 1; i >= 0; i--) {
      const span = order[i];
      let first: Span | undefined;
      let last: Span | undefined;
      for (const child of span.children) {
        const r = range.get(child.spanId);
        if (!r) continue;
        if (!first || r.first.startTime < first.startTime) first = r.first;
        if (!last || r.last.startTime > last.startTime) last = r.last;
      }
      if (!first && isModelCall(span)) first = last = span;
      if (first && last) range.set(span.spanId, { first, last });
    }

    const byId = new Map(order.map(span => [span.spanId, span]));
    for (const [spanId, { first, last }] of range) {
      const anchor = byId.get(spanId)!;
      mappings.push({
        invocationId: spanId,
        userInputSpanId: carries(anchor, 'user') ? spanId : first.spanId,
        finalResponseSpanId: carries(anchor, 'response') ? spanId : last.spanId,
      });
    }
  }

  return mappings;
}

export function applyEditsAndSerialize(
  parsedFile: ParsedTraceFile,
  invocations: Invocation[],
  editMappings: SpanEditMapping[],
  originalInvocations: Invocation[] = []
): string {
  const mappingByInvId = new Map(editMappings.map(m => [m.invocationId, m]));
  const originalById = new Map(originalInvocations.map(inv => [inv.invocationId, inv]));

  for (const inv of invocations) {
    const original = originalById.get(inv.invocationId);
    if (original) patchToolCalls(parsedFile, original, inv);

    const mapping = mappingByInvId.get(inv.invocationId);
    if (!mapping) continue;

    const userText = inv.userContent?.parts?.[0]?.text;
    const responseText = inv.finalResponse?.parts?.[0]?.text;

    if (userText !== undefined) {
      patchSpan(parsedFile, mapping.userInputSpanId, 'user', userText);
    }
    if (responseText !== undefined) {
      patchSpan(parsedFile, mapping.finalResponseSpanId, 'response', responseText);
    }
  }

  return serialize(parsedFile);
}

interface AttrStore {
  get(key: string): unknown;
  set(key: string, value: string): void;
}

function otlpStore(rawSpan: RawSpan): AttrStore {
  // Span attributes first, then span event attributes (some frameworks put messages in events).
  const lists = [rawSpan.attributes, ...(rawSpan.events || []).map(e => e.attributes)].filter(
    (attrs): attrs is RawAttr[] => Array.isArray(attrs)
  );
  const find = (key: string) => {
    for (const attrs of lists) {
      const attr = attrs.find(a => a.key === key);
      if (attr) return attr;
    }
    return undefined;
  };
  return {
    get: key => find(key)?.value?.stringValue,
    set: (key, value) => {
      for (const attrs of lists) {
        for (const attr of attrs) {
          if (attr.key === key && attr.value?.stringValue !== undefined) attr.value = { stringValue: value };
        }
      }
    },
  };
}

function jaegerStore(rawSpan: RawSpan): AttrStore {
  const tags: RawTag[] = Array.isArray(rawSpan.tags) ? rawSpan.tags : [];
  return {
    get: key => tags.find(t => t.key === key)?.value,
    set: (key, value) => {
      const tag = tags.find(t => t.key === key);
      if (tag) tag.value = value;
    },
  };
}

/** Patch every representation of the message the span carries, so the file stays consistent
 * whichever one a reader prefers. */
function patchSpan(parsedFile: ParsedTraceFile, spanId: string, field: Field, newText: string): void {
  const locRef = parsedFile.spanIndex.get(spanId);
  if (!locRef) return;
  const raw = locRef.raw as RawSpan;
  const store = parsedFile.format === 'jaeger' ? jaegerStore(raw) : otlpStore(raw);

  for (const key of MESSAGE_KEYS[field]) {
    const value = store.get(key);
    if (typeof value !== 'string') continue;
    const patched = patchJson(value, data => patchGenAIJsonValue(data, field, newText));
    if (patched !== null) store.set(key, patched);
  }

  const adkKey = field === 'user' ? ADK_REQUEST_KEY : ADK_RESPONSE_KEY;
  const adkValue = store.get(adkKey);
  if (typeof adkValue === 'string') {
    const patched = patchJson(adkValue, data => patchAdkJsonValue(data, field, newText));
    if (patched !== null) store.set(adkKey, patched);
  }

  patchIndexed(store, field, newText);
}

/** OpenLLMetry style ``gen_ai.prompt.N.role`` / ``.content``: the last message with a matching role. */
function patchIndexed(store: AttrStore, field: Field, newText: string): void {
  const prefix = INDEXED_PREFIX[field];
  const roles = field === 'user' ? USER_ROLES : ASSISTANT_ROLES;
  let target: number | null = null;
  for (let n = 0; store.get(`${prefix}${n}.role`) !== undefined || store.get(`${prefix}${n}.content`) !== undefined; n++) {
    const role = store.get(`${prefix}${n}.role`);
    const roleMatches = role === undefined || (typeof role === 'string' && roles.includes(role));
    if (roleMatches && typeof store.get(`${prefix}${n}.content`) === 'string') {
      target = n;
    }
  }
  if (target !== null) store.set(`${prefix}${target}.content`, newText);
}

type JsonRecord = Record<string, unknown>;

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function textParts(parts: unknown): JsonRecord[] {
  return Array.isArray(parts) ? parts.filter((p): p is JsonRecord => isRecord(p) && p.text !== undefined) : [];
}

function roleOf(msg: unknown): string {
  return isRecord(msg) && typeof msg.role === 'string' ? msg.role : '';
}

function patchJson(jsonStr: string, patch: (data: unknown) => string): string | null {
  try {
    return patch(JSON.parse(jsonStr));
  } catch {
    return null;
  }
}

function patchAdkJsonValue(data: unknown, field: 'user' | 'response', newText: string): string {
  if (!isRecord(data)) return JSON.stringify(data);
  if (field === 'user') {
    const contents = data.contents;
    if (Array.isArray(contents)) {
      for (let i = contents.length - 1; i >= 0; i--) {
        const content = contents[i];
        if (isRecord(content) && content.role === 'user') {
          const parts = textParts(content.parts);
          if (parts.length > 0) {
            parts[0].text = newText;
            break;
          }
        }
      }
    }
  } else {
    const parts = isRecord(data.content) ? textParts(data.content.parts) : [];
    if (parts.length > 0) {
      parts[0].text = newText;
    }
  }

  return JSON.stringify(data);
}

function hasText(msg: unknown): boolean {
  if (!isRecord(msg)) return false;
  if (typeof msg.content === 'string' && msg.content) return true;
  if (Array.isArray(msg.content) && msg.content.some(item => isRecord(item) && item.text)) return true;
  return Array.isArray(msg.parts) && msg.parts.some(p => isRecord(p) && p.type === 'text');
}

function patchGenAIJsonValue(data: unknown, field: 'user' | 'response', newText: string): string {
  if (!Array.isArray(data)) return JSON.stringify(data);
  // A tool request has no text to replace; leave it rather than invent an answer.
  if (field === 'response' && !data.some(msg => ASSISTANT_ROLES.includes(roleOf(msg)) && hasText(msg))) {
    return JSON.stringify(data);
  }

  const targetRoles = field === 'user' ? USER_ROLES : ASSISTANT_ROLES;

  for (let i = data.length - 1; i >= 0; i--) {
    const msg = data[i];
    if (!isRecord(msg) || !targetRoles.includes(roleOf(msg))) continue;

    if (typeof msg.content === 'string') {
      msg.content = newText;
      break;
    }
    if (Array.isArray(msg.content)) {
      const textItem = msg.content.find(item => isRecord(item) && item.text);
      if (isRecord(textItem)) {
        textItem.text = newText;
        break;
      }
    }
    if (Array.isArray(msg.parts)) {
      const textPart = msg.parts.find(p => isRecord(p) && p.type === 'text');
      if (isRecord(textPart)) {
        textPart.content = newText;
        break;
      }
    }
    msg.content = newText;
    break;
  }

  return JSON.stringify(data);
}

/**
 * The response a tool call got: the one with the same id. A call without an id takes the response
 * with its name in the same order among calls of that name, or the one at its position when every
 * call has a response.
 */
export function responseFor(responses: ToolResponse[], calls: ToolCall[], index: number): ToolResponse | undefined {
  const call = calls[index];
  if (call.id) return responses.find(r => r.id === call.id);
  const nth = calls.slice(0, index).filter(c => !c.id && c.name === call.name).length;
  const named = responses.filter(r => !r.id && r.name === call.name)[nth];
  return named ?? (responses.length === calls.length ? responses[index] : undefined);
}

interface ToolEdit {
  before: ToolCall;
  after: ToolCall;
  responseBefore?: ToolResponse;
  responseAfter?: ToolResponse;
}

/**
 * Write edited tool calls back to every place the backend reads them from: tool spans
 * (``gen_ai.tool.*`` and ADK's ``tool_call_args`` / ``tool_response``) and the tool call and
 * tool response parts of model messages (semconv and ADK ``function_call`` / ``function_response``).
 * A call is found by its original id, or by its original name when it has none.
 */
function patchToolCalls(parsedFile: ParsedTraceFile, original: Invocation, edited: Invocation): void {
  const before = original.intermediateData?.toolUses || [];
  const after = edited.intermediateData?.toolUses || [];
  const responsesBefore = original.intermediateData?.toolResponses || [];
  const responsesAfter = edited.intermediateData?.toolResponses || [];

  const edits: ToolEdit[] = [];
  before.forEach((call, i) => {
    const next = after[i];
    if (!next) return;
    const responseBefore = responseFor(responsesBefore, before, i);
    const responseAfter = responseBefore ? responsesAfter[responsesBefore.indexOf(responseBefore)] : undefined;
    if (JSON.stringify([call, responseBefore]) !== JSON.stringify([next, responseAfter])) {
      edits.push({ before: call, after: next, responseBefore, responseAfter });
    }
  });
  if (edits.length === 0) return;

  for (const { raw } of parsedFile.spanIndex.values()) {
    const span = raw as RawSpan;
    const store = parsedFile.format === 'jaeger' ? jaegerStore(span) : otlpStore(span);
    for (const edit of edits) {
      patchToolSpan(span, store, edit);
      for (const key of [...MESSAGE_KEYS.user, ...MESSAGE_KEYS.response, ADK_REQUEST_KEY, ADK_RESPONSE_KEY]) {
        const value = store.get(key);
        if (typeof value !== 'string') continue;
        const patched = patchJson(value, data => {
          const unchanged = JSON.stringify(data);
          const result = JSON.stringify(patchToolParts(data, edit));
          return result === unchanged ? value : result;
        });
        if (patched !== null && patched !== value) store.set(key, patched);
      }
    }
  }
}

function matchesCall(id: unknown, name: unknown, call: ToolCall): boolean {
  return call.id && id ? id === call.id : name === call.name;
}

function patchToolSpan(span: RawSpan, store: AttrStore, { before, after, responseBefore, responseAfter }: ToolEdit): void {
  const name = store.get(TOOL_NAME_KEY);
  if (name === undefined || !matchesCall(store.get(TOOL_CALL_ID_KEY), name, before)) return;

  if (after.name !== before.name) {
    store.set(TOOL_NAME_KEY, after.name);
    for (const key of ['name', 'operationName'] as const) {
      if (span[key] === `${TOOL_SPAN_PREFIX}${before.name}`) span[key] = `${TOOL_SPAN_PREFIX}${after.name}`;
    }
  }
  if (after.id !== before.id && after.id !== undefined) store.set(TOOL_CALL_ID_KEY, after.id);
  if (JSON.stringify(after.args) !== JSON.stringify(before.args)) {
    for (const key of [TOOL_ARGS_KEY, ADK_TOOL_ARGS_KEY]) {
      if (typeof store.get(key) === 'string') store.set(key, JSON.stringify(after.args));
    }
  }
  if (responseAfter && JSON.stringify(responseAfter.response) !== JSON.stringify(responseBefore?.response)) {
    for (const key of [TOOL_RESULT_KEY, ADK_TOOL_RESPONSE_KEY]) {
      if (typeof store.get(key) === 'string') store.set(key, JSON.stringify(responseAfter.response));
    }
  }
}

/** Patch tool call and tool response parts anywhere in a message document. */
function patchToolParts(data: unknown, edit: ToolEdit): unknown {
  if (Array.isArray(data)) return data.map(item => patchToolParts(item, edit));
  if (!isRecord(data)) return data;
  const { before, after, responseAfter } = edit;
  const out: JsonRecord = {};
  for (const [key, value] of Object.entries(data)) out[key] = patchToolParts(value, edit);

  const newId = after.id !== before.id ? after.id : undefined;
  if (out.type === 'tool_call' && matchesCall(out.id, out.name, before)) {
    out.name = after.name;
    if (newId !== undefined) out.id = newId;
    out.arguments = typeof out.arguments === 'string' ? JSON.stringify(after.args) : after.args;
  }
  if (out.type === 'tool_call_response' && matchesCall(out.id, out.name ?? before.name, before)) {
    if (newId !== undefined) out.id = newId;
    if (out.name !== undefined) out.name = after.name;
    if (responseAfter) {
      out.response = typeof out.response === 'string' ? JSON.stringify(responseAfter.response) : responseAfter.response;
    }
  }
  if (isRecord(out.function_call) && matchesCall(out.function_call.id, out.function_call.name, before)) {
    out.function_call = { ...out.function_call, name: after.name, args: after.args, ...(newId !== undefined && { id: newId }) };
  }
  if (isRecord(out.function_response) && matchesCall(out.function_response.id, out.function_response.name, before)) {
    out.function_response = {
      ...out.function_response,
      name: after.name,
      ...(newId !== undefined && { id: newId }),
      ...(responseAfter && { response: responseAfter.response }),
    };
  }
  return out;
}

function serialize(parsedFile: ParsedTraceFile): string {
  if (parsedFile.format === 'otlp-jsonl') {
    return (parsedFile.rawData as unknown[]).map(line => JSON.stringify(line)).join('\n');
  }
  if (parsedFile.format === 'otlp-json') {
    return JSON.stringify(parsedFile.rawData);
  }
  return JSON.stringify(parsedFile.rawData, null, 2);
}
