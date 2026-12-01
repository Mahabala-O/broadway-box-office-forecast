// Open the app in a headless browser; if Streamlit shows its sleep page, click the wake button.
import { chromium } from "playwright";

const url = process.env.APP_URL;
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(url, { waitUntil: "domcontentloaded", timeout: 120000 });
await page.waitForTimeout(8000);
const wake = page.getByRole("button", { name: /get this app back up/i });
if (await wake.count()) {
  console.log("App was asleep, waking it up");
  await wake.first().click();
  await page.waitForTimeout(90000);
} else {
  console.log("App is awake");
}
await browser.close();
