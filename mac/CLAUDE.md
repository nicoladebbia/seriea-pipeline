# mac (SerieAI.app)

The dashboard in a native window for the Dock (owner, 2026-12-07: "an app, like the streaming hub, here on my Mac").
Same shape as `~/dev/media-platform/mac` (Hub.app), much smaller: one `WKWebView` showing the dashboard's own pages,
no logic of its own. One file, `Sources/main.swift` (AppKit), no Swift package.

- **Where the dashboard is:** `SERIEAI_ADDRESS=host:port` if set, then `http://127.0.0.1:5001` (the mini), then
  `http://nicolas-mac-mini:5001` (another Mac on the tailnet). A candidate counts only when its `/static/manifest.json`
  says `"name": "SerieAI"`. Nothing answering = the app's own "not answering" page, retried every 10 s (no system alert).
- **Links:** the dashboard's pages stay in the window (a `target=_blank` too); any other site opens in the browser.
- **Window:** a normal dark title bar (a transparent, full-size one put the window buttons over the page's logo);
  size and place remembered; closing hides it and the Dock icon brings it back. ⌘1 Today, ⌘R reload, ⌘[ / ⌘] back / forward.
- **Build:** `scripts/build-app.sh` → `build/SerieAI.app` (`swiftc`, ad-hoc signed, bundle id `com.seriea-pipeline.mac`, icon
  from `web/static/icons/icon-512.png`); `--install` copies it to /Applications; `--dock` also adds it to the Dock.
