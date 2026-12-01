import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { setupMockBackend, waitForAppReady } from './fixtures'
import { expect, test } from './test'

const ROLE = '---\nname: reviewer\ndescription: Local example reviewer\n---\nRead every line before answering.\n'

test('opens the owner’s definition without launching and shows attribution for a real child', async () => {
  const fixture = await setupMockBackend()

  try {
    const roles = join(fixture.sandbox.hermesHome, 'agents')
    mkdirSync(roles)
    writeFileSync(join(roles, 'reviewer.md'), ROLE)
    await waitForAppReady(fixture, 60_000)
    const { page } = fixture
    const composer = page.locator('[contenteditable="true"]').first()
    await composer.fill('/agents list')
    await composer.press('Enter')
    const dialog = page.getByRole('dialog', { name: 'Named agent definitions' })
    await expect(dialog.getByText('Local example reviewer')).toBeVisible()
    await expect(dialog.getByText(`user · ${join(roles, 'reviewer.md')}`)).toBeVisible()
    await dialog.getByRole('button', { name: 'reviewer', exact: true }).click()
    const detail = page.getByRole('dialog', { name: 'reviewer' })
    expect(await detail.locator('pre').textContent()).toBe(ROLE)
    await expect(detail.getByText(/SHA-256 [0-9a-f]{64}/)).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('dialog')).toHaveCount(0)
    await expect(page.getByText('Read every line before answering.')).toHaveCount(0)

    await composer.fill('E2E_CALL(delegate_task)[{"tasks":[{"goal":"Inspect the sample","agent_profile":"reviewer"}]}]')
    await composer.press('Enter')
    const roleReceipt = page.getByText(/^reviewer · user · SHA-256 [0-9a-f]{64}$/)
    await expect(roleReceipt).toBeVisible({ timeout: 30_000 })
    await expect(roleReceipt.locator('..').getByTitle('mock-model', { exact: true })).toBeVisible()
  } finally {
    await fixture.cleanup()
  }
})
