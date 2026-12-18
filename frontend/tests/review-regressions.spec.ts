import { test, expect } from "@playwright/test";

const sources = [
  { id: "new-video", name: "New.mp4", status: "ready", progress: "Ready", segments: 5 },
  { id: "old-video", name: "Old.mp4", status: "ready", progress: "Ready", segments: 3 },
];
const finished = 'event: delta\ndata: {"text":"Finished"}\n\nevent: done\ndata: {}\n\n';

test.beforeEach(async ({ page }) => {
  await page.route("**/api/**", r => r.fulfill({ status: 404, json: {detail: "Unexpected test API"} }));
  await page.route("**/api/health", r => r.fulfill({ json: {openai_configured: true, chat_configured: true} }));
  await page.route("**/api/contents", r => r.fulfill({ json: sources }));
  await page.route("**/api/chats", r => r.fulfill({ json: [{id: "old-chat", title: "Old match"}] }));
  await page.route("**/api/chats/old-chat", r => r.fulfill({ json: [
    {role: "user", content: "Old match question"}, {role: "assistant", content: "Old match answer"},
  ] }));
  await page.route("**/api/chats/old-chat/scope", r => r.fulfill({ json: {
    content_ids: ["old-video"], all_sources: false, match_id: "old-match", available: true,
  } }));
});

test("history restores saved source and match filter before continuation", async ({page}) => {
  let request: any;
  await page.route("**/api/chat", r => {
    request = r.request().postDataJSON();
    return r.fulfill({contentType: "text/event-stream", body: finished});
  });
  await page.goto("/");
  await expect(page.locator("#scope-name")).toHaveText("New.mp4");
  await page.getByRole("button", {name: "Old match", exact: true}).click();
  await expect(page.locator("#scope-name")).toHaveText("Old.mp4");
  await page.locator("#library-view").click();
  await expect(page.getByRole("checkbox", {name: "Select Old.mp4", exact: true})).toBeChecked();
  await expect(page.getByRole("checkbox", {name: "Select New.mp4", exact: true})).not.toBeChecked();
  await page.locator("#chat-view").click();
  await page.locator("#query").fill("Who scored next?");
  await page.getByRole("button", {name: "Send question"}).click();
  await expect(page.locator(".message.assistant").last()).toContainText("Finished");
  expect(request.chat_id).toBe("old-chat");
  expect(request.content_ids).toEqual(["old-video"]);
  expect(request.match_id).toBe("old-match");
});

test("legacy chat without scope remains readable but cannot send with current sources", async ({page}) => {
  let calls = 0;
  await page.route("**/api/chats/old-chat/scope", r => r.fulfill({json: {content_ids: [], all_sources: false, available: false}}));
  await page.route("**/api/chat", r => { calls++; return r.fulfill({body: finished}); });
  await page.goto("/");
  await page.getByRole("button", {name: "Old match", exact: true}).click();
  await expect(page.locator(".message.assistant")).toContainText("Old match answer");
  await page.locator("#query").fill("Follow-up");
  await page.getByRole("button", {name: "Send question"}).click();
  await expect(page.locator("#toast")).toContainText("Start a new analysis");
  expect(calls).toBe(0);
});

test("explicit empty source selection survives reload", async ({page}) => {
  await page.goto("/");
  await page.locator("#library-view").click();
  await page.getByRole("checkbox", {name: "Select New.mp4", exact: true}).uncheck();
  await expect(page.locator("#scope")).toContainText("Select a source");
  await page.reload();
  await expect(page.locator("#scope")).toContainText("Select a source");
});

test("upload is blocked while a response is in flight", async ({page}) => {
  let release!: () => void;
  const gate = new Promise<void>(resolve => {release = resolve;});
  await page.route("**/api/chat", async r => {
    await gate;
    await r.fulfill({contentType: "text/event-stream", body: finished});
  });
  await page.goto("/");
  await expect(page.locator("#scope-name")).toHaveText("New.mp4");
  await page.locator("#query").fill("Analyze");
  await page.getByRole("button", {name: "Send question"}).click();
  await expect(page.getByRole("button", {name: "Stop response"})).toBeVisible();
  await page.locator("#upload").click();
  await expect(page.locator("#toast")).toContainText("before uploading");
  await expect(page.locator("#upload-modal")).not.toBeVisible();
  await expect(page.locator("#scope-name")).toHaveText("New.mp4");
  release();
  await expect(page.getByRole("button", {name: "Send question"})).toBeVisible();
});

test("pending upload cannot race with question submission", async ({page}) => {
  let release!: () => void;
  let calls = 0;
  const gate = new Promise<void>(resolve => {release = resolve;});
  await page.route("**/api/contents", async r => {
    if (r.request().method() === "POST") {
      await gate;
      return r.fulfill({json: {id: "old-video"}});
    }
    return r.fulfill({json: sources});
  });
  await page.route("**/api/chat", r => {calls++; return r.fulfill({body: finished});});
  await page.goto("/");
  await expect(page.locator("#scope-name")).toHaveText("New.mp4");
  await page.locator("#upload").click();
  await page.locator("#file").setInputFiles({name: "Old.mp4", mimeType: "video/mp4", buffer: Buffer.from("synthetic")});
  await page.getByRole("button", {name: "Upload and process"}).click();
  await page.locator("#upload-modal").getByRole("button", {name: "Close", exact: true}).click();
  await page.locator("#query").fill("Analyze");
  await page.getByRole("button", {name: "Send question"}).click();
  await expect(page.locator("#toast")).toContainText("Wait for the current upload");
  expect(calls).toBe(0);
  release();
  await expect(page.locator("#scope-name")).toHaveText("Old.mp4");
});

test("server resolved all-source scope becomes a stable selection", async ({page}) => {
  const requests: any[] = [];
  await page.route("**/api/chat", r => {
    requests.push(r.request().postDataJSON());
    const scope = {content_ids: ["old-video", "new-video"], all_sources: false, match_id: null};
    return r.fulfill({contentType: "text/event-stream", body:
      `event: chat\ndata: ${JSON.stringify({id: "new-chat", scope})}\n\n${finished}`});
  });
  await page.goto("/");
  await expect(page.locator("#scope-name")).toHaveText("New.mp4");
  await page.getByRole("button", {name: "Use all sources", exact: true}).click();
  await page.locator("#query").fill("Compare");
  await page.getByRole("button", {name: "Send question"}).click();
  await expect(page.locator("#scope")).toContainText("Selected sources: 2");
  await expect(page.getByRole("button", {name: "Send question"})).toBeVisible();
  await page.locator("#query").fill("Continue");
  await page.getByRole("button", {name: "Send question"}).click();
  await expect(page.locator(".message.assistant").last()).toContainText("Finished");
  expect(requests[0].all_sources).toBe(true);
  expect(requests[1].all_sources).toBe(false);
  expect(requests[1].content_ids).toEqual(["old-video", "new-video"]);
});
