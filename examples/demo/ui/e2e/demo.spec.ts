import { expect, test, type Page } from '@playwright/test'

async function send(page: Page, text: string) {
  const composer = page.getByPlaceholder(/ask anything|reply/)
  if (process.env.ACTANT_RECORD_VIDEO === '1') {
    await composer.pressSequentially(text, { delay: 55 })
    await page.waitForTimeout(700)
  } else {
    await composer.fill(text)
  }
  await page.getByRole('button', { name: 'Send' }).click()
}

async function recordingPause(page: Page, milliseconds = 2_500) {
  if (process.env.ACTANT_RECORD_VIDEO === '1') {
    await page.waitForTimeout(milliseconds)
  }
}

test('exercises streaming, approvals, questions, and durable delegation', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByText('connected', { exact: true })).toBeVisible()
  await send(page, 'Show me an approval')
  await expect(page.getByText('approval needed', { exact: true })).toBeVisible({
    timeout: 15_000,
  })
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toBeVisible()

  await send(page, 'Ask me a question')
  await expect(page.getByText('agent is asking', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Streaming response' }).click()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toHaveCount(2)

  await send(page, 'Delegate this to a subagent')
  const researcher = page.getByRole('button', { name: 'task → researcher ok' })
  const reply = page.getByText(/^Durable delegation verified/)
  const finished = page.getByText('The delegated task has finished.', { exact: true })
  await expect(finished).toBeVisible({ timeout: 15_000 })
  await expect(researcher).toHaveCount(1)
  await expect(reply).toBeVisible()
  await page.reload()
  await expect(page.getByText('connected', { exact: true })).toBeVisible()
  await expect(researcher).toHaveCount(1)
  await expect(reply).toBeVisible()
  await expect(finished).toBeVisible()
  await expect(page.getByText(/Subagent finished:/)).toHaveCount(0)
})

test('holds mixed tool groups and surfaces nested subagent approval', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByText('connected', { exact: true })).toBeVisible()

  await send(page, 'Run a mixed parallel tool group')
  await expect(
    page.getByText('get_current_time', { exact: true }),
  ).toBeVisible()
  await expect(page.getByText('approval needed', { exact: true })).toBeVisible()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toHaveCount(0)
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toBeVisible()

  await send(page, 'Delegate an approval task to a subagent')
  await expect(page.getByText('approval needed', { exact: true })).toBeVisible({
    timeout: 15_000,
  })
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(
    page.getByText('The delegated task has finished.', { exact: true }),
  ).toBeVisible({ timeout: 15_000 })
  await expect(page.getByRole('button', { name: 'task → researcher ok' })).toHaveCount(1)
  await expect(page.getByText('approval needed', { exact: true })).toHaveCount(0)
})

test('has a natural deferred question and parallel weather tools', async ({
  page,
}) => {
  test.setTimeout(process.env.ACTANT_RECORD_VIDEO === '1' ? 60_000 : 30_000)
  await page.goto('/')
  await expect(page.getByText('connected', { exact: true })).toBeVisible()
  await recordingPause(page, 2_000)

  await send(page, 'Help me choose a pizza for tonight')
  await expect(page.getByText('agent is asking', { exact: true })).toBeVisible({
    timeout: 15_000,
  })
  await expect(
    page.getByText('What kind of pizza sounds good right now?', {
      exact: true,
    }),
  ).toBeVisible()
  await recordingPause(page, 3_500)
  await page.getByRole('button', { name: 'Surprise me' }).click()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toBeVisible()
  await recordingPause(page, 2_500)

  await send(page, 'What is the weather in New York, London, and Tokyo?')
  await expect(page.getByRole('button', { name: /^get_weather/ })).toHaveCount(
    3,
  )
  await expect(page.getByText(/Share New York.*weather service/)).toBeVisible()
  await recordingPause(page, 3_500)
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(page.getByText(/Share London.*weather service/)).toBeVisible({
    timeout: 15_000,
  })
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toHaveCount(1)
  await recordingPause(page, 3_000)
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(page.getByText(/Share Tokyo.*weather service/)).toBeVisible({
    timeout: 15_000,
  })
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toHaveCount(1)
  await recordingPause(page, 3_000)
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toHaveCount(2, { timeout: 15_000 })
  await recordingPause(page, 5_000)
})

test('continues the same thread after cancelling a partially resolved group', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByText('connected', { exact: true })).toBeVisible()

  await send(page, 'Check the weather in New York, London, and Tokyo')
  await expect(page.getByRole('button', { name: /^get_weather/ })).toHaveCount(
    3,
  )
  await expect(page.getByText(/Share New York.*weather service/)).toBeVisible()
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(page.getByText(/Share London.*weather service/)).toBeVisible({
    timeout: 15_000,
  })

  const threadId = new URL(page.url()).pathname.split('/').at(-1)
  const cancelled = await page.request.delete(
    `http://localhost:8181/api/threads/${encodeURIComponent(threadId ?? '')}`,
  )
  expect(cancelled.status()).toBe(204)

  await expect
    .poll(async () => {
      const response = await page.request.get(
        'http://localhost:8181/api/threads',
      )
      const threads = (await response.json()) as Array<{
        id: string
        status: string
      }>
      return threads.find((thread) => thread.id === threadId)?.status
    })
    .toBe('cancelled')
  await page.reload()
  await expect(page.getByText('connected', { exact: true })).toBeVisible()

  await send(page, 'Sorry, can you continue what you were doing?')
  await expect(page.getByRole('button', { name: /^get_weather/ })).toHaveCount(
    4,
    {
      timeout: 15_000,
    },
  )
  await expect(page.getByText('approval needed', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Approve' }).click()
  await expect(
    page.getByText('Done — the result came back', { exact: false }),
  ).toBeVisible()
})
