import { test, expect } from "@playwright/test";
test.use({ channel: "chrome" });
test("all study pages and controls", async ({ page }) => {
  test.setTimeout(90000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto("http://127.0.0.1:8077");
  const select = (s: string) => page.getByLabel(s, { exact: true });
  const button = (s: string) =>
    page.getByRole("button", { name: s, exact: true });
  const capture = async (name: string) => {
    await expect(page.locator("article section").first()).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({
      path: "../reports/screenshots/" + name + ".png",
      fullPage: !name.includes("failures"),
    });
    await page.setViewportSize({ width: 1100, height: 780 });
    await expect
      .poll(() => page.evaluate(() => document.body.scrollWidth <= innerWidth))
      .toBeTruthy();
    await page.screenshot({
      path: "../outputs/laptop-" + name + ".png",
      fullPage: false,
    });
    await page.setViewportSize({ width: 1440, height: 960 });
  };
  await capture("01-overview");
  await button("ECG Workspace").click();
  await expect(page.locator(".trace")).toHaveCount(12);
  await capture("02-workspace");
  await select("Lead").selectOption("II");
  await button("Overlay").click();
  await expect(page.locator(".trace path")).toHaveCount(2);
  await select("Window").selectOption("2 s");
  await select("Range").selectOption("±4 mV");
  await select("Pan").fill("300");
  await expect(page.getByText("Pan · 3.00–5.00 s")).toBeVisible();
  await button("Next record").click();
  await expect(select("Record")).toHaveValue("2");
  await button("Classification & Uncertainty").click();
  await capture("03-classification");
  await select("Class").selectOption("HYP");
  await expect(page.locator(".heat")).toHaveCount(3);
  await button("Model Evaluation").click();
  await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
  await capture("04-evaluation");
  await select("Decision rule").selectOption("fixed");
  await select("Group").selectOption("Documented");
  await expect(page.getByText(/513 ECGs/)).toBeVisible();
  await button("Reliability Simulator").click();
  await expect(page.getByText("1,726", { exact: true })).toBeVisible();
  await capture("05-simulator");
  await select("Signal subgroup").selectOption("Documented");
  await select("Review signal").selectOption("Dropout");
  await select("Coverage").fill("70");
  await expect(page.getByText("359", { exact: true }).first()).toBeVisible();
  await select("Compare with").selectOption("Quality");
  await select("Model · v1").selectOption("Forest");
  await expect(page.getByText(/Quality at this coverage/)).toBeVisible();
  await select("Model · v1").selectOption("Residual");
  await button("Failure Analysis").click();
  await expect(page.locator("td button").first()).toBeVisible();
  await capture("06-failures");
  await select("Inspect").selectOption("High entropy");
  await page.locator("td button").first().click();
  await expect(page.locator(".trace")).toHaveCount(12);
  await button("Model Governance").click();
  await capture("07-governance");
  expect(errors).toEqual([]);
});
