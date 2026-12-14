import React, { useState } from 'react';
import { css } from '@emotion/react';
import { Input, Tag } from 'antd';
import type { JsonObject } from '@bufbuild/protobuf';
import type { Invocation, ToolCall, ToolResponse } from '../../lib/types';
import { responseFor } from '../../lib/trace-patcher';

interface InvocationEditorProps {
  invocation: Invocation;
  onChange: (invocation: Invocation) => void;
}

export const InvocationEditor: React.FC<InvocationEditorProps> = ({
  invocation,
  onChange,
}) => {
  const userText = invocation.userContent?.parts?.[0]?.text || '';
  const responseText = invocation.finalResponse?.parts?.[0]?.text || '';
  const toolUses = invocation.intermediateData?.toolUses || [];
  const toolResponses = invocation.intermediateData?.toolResponses || [];

  const handleUserContentChange = (text: string) => {
    const updated = { ...invocation };
    updated.userContent = {
      role: 'user',
      parts: [{ text }],
    };
    onChange(updated);
  };

  const handleFinalResponseChange = (text: string) => {
    const updated = { ...invocation };
    updated.finalResponse = {
      role: 'model',
      parts: [{ text }],
    };
    onChange(updated);
  };

  const handleToolChange = (index: number, call: ToolCall, response: ToolResponse | undefined) => {
    const responseIndex = toolResponses.indexOf(responseFor(toolResponses, toolUses, index)!);
    onChange({
      ...invocation,
      intermediateData: {
        toolUses: toolUses.map((c, i) => (i === index ? call : c)),
        toolResponses:
          response && responseIndex >= 0
            ? toolResponses.map((r, i) => (i === responseIndex ? response : r))
            : toolResponses,
      },
    });
  };

  return (
    <div css={containerStyle}>
      <div css={sectionStyle}>
        <div css={labelStyle}>
          <Tag color="purple">User Input</Tag>
          <span>Extracted from first call_llm span</span>
        </div>
        <Input.TextArea
          value={userText}
          onChange={(e) => handleUserContentChange(e.target.value)}
          rows={2}
          placeholder="User input text"
        />
      </div>

      <div css={sectionStyle}>
        <div css={labelStyle}>
          <Tag color="cyan">Final Response</Tag>
          <span>Extracted from last call_llm span</span>
        </div>
        <Input.TextArea
          value={responseText}
          onChange={(e) => handleFinalResponseChange(e.target.value)}
          rows={3}
          placeholder="Model response text"
        />
      </div>

      {toolUses.length > 0 && (
        <div css={sectionStyle}>
          <div css={labelStyle}>
            <Tag color="lime">Tool Trajectory</Tag>
            <span>{toolUses.length} tool call{toolUses.length !== 1 ? 's' : ''}</span>
          </div>
          {toolUses.map((call, i) => (
            <ToolCallEditor
              key={i}
              call={call}
              response={responseFor(toolResponses, toolUses, i)}
              onChange={(c, r) => handleToolChange(i, c, r)}
            />
          ))}
        </div>
      )}
    </div>
  );
};

interface ToolCallEditorProps {
  call: ToolCall;
  response?: ToolResponse;
  onChange: (call: ToolCall, response: ToolResponse | undefined) => void;
}

/** One tool call. Arguments and response are edited as JSON text and applied once they parse. */
const ToolCallEditor: React.FC<ToolCallEditorProps> = ({ call, response, onChange }) => {
  const [argsText, setArgsText] = useState(() => JSON.stringify(call.args, null, 2));
  const [responseText, setResponseText] = useState(() => JSON.stringify(response?.response ?? {}, null, 2));
  const [argsError, setArgsError] = useState(false);
  const [responseError, setResponseError] = useState(false);

  const parseObject = (text: string): JsonObject | null => {
    try {
      const value = JSON.parse(text);
      return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
    } catch {
      return null;
    }
  };

  const handleArgsChange = (text: string) => {
    setArgsText(text);
    const args = parseObject(text);
    setArgsError(args === null);
    if (args) onChange({ ...call, args }, response);
  };

  const handleResponseChange = (text: string) => {
    setResponseText(text);
    const value = parseObject(text);
    setResponseError(value === null);
    if (value && response) onChange(call, { ...response, response: value });
  };

  return (
    <div css={toolCallStyle}>
      <div css={toolRowStyle}>
        <Input
          addonBefore="Name"
          value={call.name}
          onChange={(e) => onChange({ ...call, name: e.target.value }, response && { ...response, name: e.target.value })}
        />
        <Input
          addonBefore="ID"
          value={call.id ?? ''}
          placeholder="none"
          onChange={(e) => onChange({ ...call, id: e.target.value }, response && { ...response, id: e.target.value })}
        />
      </div>
      <div css={fieldLabelStyle}>Arguments (JSON)</div>
      <Input.TextArea
        value={argsText}
        onChange={(e) => handleArgsChange(e.target.value)}
        status={argsError ? 'error' : undefined}
        autoSize={{ minRows: 2, maxRows: 10 }}
        css={monoStyle}
      />
      {response && (
        <>
          <div css={fieldLabelStyle}>Response (JSON)</div>
          <Input.TextArea
            value={responseText}
            onChange={(e) => handleResponseChange(e.target.value)}
            status={responseError ? 'error' : undefined}
            autoSize={{ minRows: 2, maxRows: 10 }}
            css={monoStyle}
          />
        </>
      )}
    </div>
  );
};

const toolCallStyle = css`
  border: 1px solid var(--border-default);
  border-radius: 4px;
  padding: 8px;
  margin-bottom: 8px;

  &:last-child {
    margin-bottom: 0;
  }
`;

const toolRowStyle = css`
  display: flex;
  gap: 8px;
`;

const fieldLabelStyle = css`
  margin: 8px 0 4px;
  font-size: 0.75rem;
  color: var(--text-secondary);
`;

const monoStyle = css`
  font-family: monospace;
  font-size: 0.75rem;
`;

const containerStyle = css`
  background: var(--bg-primary);
  border: 1px solid var(--border-default);
  border-radius: 4px;
  padding: 12px;
  margin-bottom: 12px;

  &:last-child {
    margin-bottom: 0;
  }
`;

const sectionStyle = css`
  margin-bottom: 12px;

  &:last-child {
    margin-bottom: 0;
  }
`;

const labelStyle = css`
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
  font-size: 0.75rem;
  color: var(--text-secondary);
`;
