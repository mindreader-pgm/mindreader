// Relays content-script calls to the local MindReader server (demo/server.py).
// One session per tab, so a list page and the detail pages opened from it share a session.
const SERVER = "http://127.0.0.1:8765";
const PATHS = new Set(["/extract", "/observe", "/state", "/reset"]);

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.type !== "api" || !PATHS.has(msg.path)) return false;
  const body = { ...msg.body, session: `tab${sender.tab ? sender.tab.id : "x"}` };
  fetch(SERVER + msg.path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
    .then((r) => r.json())
    .then(sendResponse)
    .catch((e) => sendResponse({ error: String(e) }));
  return true; // async response
});

chrome.action.onClicked.addListener((tab) => {
  if (tab.id !== undefined) chrome.tabs.sendMessage(tab.id, { type: "toggle" });
});
