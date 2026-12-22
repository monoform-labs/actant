import { expect, spyOn, test } from 'bun:test'
import { act, renderHook, waitFor } from '@testing-library/react'
import { createApi } from '../api'
import { useAgentConsole } from '../useAgentConsole'

test('a retry reuses the request ID and optimistic row, a new send gets a fresh ID', async () => {
  const ids: string[] = []
  const http: { fetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> } = globalThis
  const server = spyOn(http, 'fetch').mockImplementation(async (_path, options) => {
    if (options?.method !== 'POST') return Response.json([])
    ids.push(JSON.parse(String(options.body)).request_id)
    if (ids.length === 1) throw new TypeError('lost response')
    return new Response(null, { status: 202 })
  })
  try {
    const api = createApi('http://demo')
    const { result } = renderHook(() => useAgentConsole({ api, threadId: 't1' }))
    await waitFor(() => expect(result.current.isLoadingHistory).toBe(false))
    await act(() => result.current.sendMessage('hello'))
    expect(result.current.sendError).toBe('lost response')
    await act(async () => result.current.retrySend())
    expect(result.current.sendError).toBeNull()
    expect(result.current.entries).toHaveLength(1)
    await act(() => result.current.sendMessage('hello'))
    expect(result.current.entries).toHaveLength(2)
    expect(ids).toHaveLength(3)
    expect(ids[0]).toBeTruthy()
    expect(ids[1]).toBe(ids[0])
    expect(ids[2]).not.toBe(ids[0])
  } finally {
    server.mockRestore()
  }
})
