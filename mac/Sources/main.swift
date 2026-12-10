// SerieAI.app: the dashboard in a native window for the Dock (owner, 2026-12-07: "an app, like the
// streaming hub, here on my Mac"). Same shape as media-platform/mac (Hub.app): one WKWebView, the
// dashboard's own pages, links to other sites in the browser. No logic of its own.
import AppKit
import WebKit

/// Where the dashboard is: this Mac first, then the mini over Tailscale (another Mac). A candidate counts
/// only when its manifest says it is SerieAI (other projects sit on nearby ports).
let candidates = [
    ProcessInfo.processInfo.environment["SERIEAI_ADDRESS"].map { "http://\($0)" },
    "http://127.0.0.1:5001",
    "http://nicolas-mac-mini:5001",
].compactMap { $0 }.compactMap(URL.init(string:))

func isSerieAI(_ base: URL) async -> Bool {
    var req = URLRequest(url: base.appending(path: "static/manifest.json"), timeoutInterval: 3)
    req.cachePolicy = .reloadIgnoringLocalCacheData
    guard let (data, resp) = try? await URLSession.shared.data(for: req),
          (resp as? HTTPURLResponse)?.statusCode == 200,
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return false }
    return json["name"] as? String == "SerieAI"
}

@MainActor
final class Controller: NSObject, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate {
    let window: NSWindow
    let web: WKWebView
    var base: URL?

    override init() {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()
        config.preferences.isElementFullscreenEnabled = true
        web = WKWebView(frame: .zero, configuration: config)
        web.allowsBackForwardNavigationGestures = true
        web.setValue(false, forKey: "drawsBackground") // the page's own night colour shows while it loads
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 860),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        super.init()
        window.title = "SerieAI"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(red: 0.047, green: 0.078, blue: 0.067, alpha: 1) // #0c1411
        window.appearance = NSAppearance(named: .darkAqua)
        window.minSize = NSSize(width: 420, height: 560)
        window.contentView = web
        window.delegate = self
        window.isReleasedWhenClosed = false
        window.setFrameAutosaveName("SerieAIMain")
        if !window.setFrameUsingName("SerieAIMain") { window.center() }
        web.navigationDelegate = self
        web.uiDelegate = self
    }

    func start() {
        window.makeKeyAndOrderFront(nil)
        Task { await connect() }
    }

    func connect() async {
        for c in candidates where await isSerieAI(c) {
            base = c
            web.load(URLRequest(url: c))
            return
        }
        showDown()
    }

    /// The dashboard did not answer: the app's own page, in the dashboard's colours, never a system alert.
    func showDown() {
        let tried = candidates.map(\.absoluteString).joined(separator: " · ")
        let html = """
        <html><body style="margin:0;height:100vh;display:grid;place-items:center;background:#0c1411;color:#ece8da;
        font:15px -apple-system,system-ui;text-align:center"><div><div style="font-size:28px;font-weight:800;margin-bottom:10px">
        SerieAI is not answering</div><div style="color:#8f9a92;max-width:46ch;line-height:1.5">The dashboard runs on the Mac mini
        (launchd job com.seriea-pipeline.web-dashboard). Tried: \(tried). Trying again every 10 seconds.</div>
        <a href="serieai:retry" style="display:inline-block;margin-top:18px;padding:10px 20px;border-radius:999px;background:#a3e635;
        color:#0c1411;font-weight:700;text-decoration:none">Try now</a></div></body></html>
        """
        web.loadHTMLString(html, baseURL: nil)
        Task {
            try? await Task.sleep(for: .seconds(10))
            if base == nil { await connect() }
        }
    }

    func reload() {
        if base == nil { Task { await connect() } } else { web.reload() }
    }

    func home() {
        if let b = base { web.load(URLRequest(url: b)) } else { reload() }
    }

    func staysInside(_ url: URL) -> Bool {
        guard let b = base else { return false }
        return url.host == b.host && url.port == b.port
    }

    // MARK: navigation
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction) async -> WKNavigationActionPolicy {
        guard let url = action.request.url else { return .cancel }
        if url.scheme == "serieai" { reload(); return .cancel }
        let scheme = url.scheme?.lowercased() ?? ""
        if ["about", "blob", "data"].contains(scheme) { return .allow }
        guard action.targetFrame?.isMainFrame ?? true else { return .allow }
        if staysInside(url) {
            if action.targetFrame == nil { webView.load(action.request); return .cancel }
            return .allow
        }
        NSWorkspace.shared.open(url) // another site, mailto:, another app's link
        return .cancel
    }

    func webView(_ webView: WKWebView, createWebViewWith _: WKWebViewConfiguration, for action: WKNavigationAction,
                 windowFeatures _: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url {
            if staysInside(url) { webView.load(action.request) } else { NSWorkspace.shared.open(url) }
        }
        return nil
    }

    func webView(_: WKWebView, didFailProvisionalNavigation _: WKNavigation!, withError error: any Error) {
        if (error as NSError).code == NSURLErrorCancelled { return }
        base = nil
        showDown()
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        webView.reload()
    }

    // Closing the window keeps the app (and its live streams) ready: the Dock icon brings it back.
    func windowShouldClose(_: NSWindow) -> Bool {
        window.orderOut(nil)
        return false
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let controller = Controller()

    func applicationDidFinishLaunching(_: Notification) {
        buildMenu()
        controller.start()
        NSApp.activate()
    }

    func applicationShouldHandleReopen(_: NSApplication, hasVisibleWindows _: Bool) -> Bool {
        controller.window.makeKeyAndOrderFront(nil)
        return true
    }

    @objc func reload() { controller.reload() }
    @objc func home() { controller.home() }
    @objc func back() { controller.web.goBack() }
    @objc func forward() { controller.web.goForward() }
    @objc func show() { controller.window.makeKeyAndOrderFront(nil) }

    func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Hide SerieAI", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit SerieAI", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        main.addItem(appItem)

        let editItem = NSMenuItem()
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = edit
        main.addItem(editItem)

        let viewItem = NSMenuItem()
        let view = NSMenu(title: "View")
        for (title, sel, key) in [("Today", #selector(home), "1"), ("Reload", #selector(reload), "r"),
                                  ("Back", #selector(back), "["), ("Forward", #selector(forward), "]")] {
            let item = NSMenuItem(title: title, action: sel, keyEquivalent: key)
            item.target = self
            view.addItem(item)
        }
        view.addItem(.separator())
        view.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        view.items.last?.keyEquivalentModifierMask = [.command, .control]
        viewItem.submenu = view
        main.addItem(viewItem)

        let winItem = NSMenuItem()
        let win = NSMenu(title: "Window")
        win.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        win.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let s = NSMenuItem(title: "SerieAI", action: #selector(show), keyEquivalent: "0")
        s.target = self
        win.addItem(s)
        winItem.submenu = win
        main.addItem(winItem)
        NSApp.mainMenu = main
        NSApp.windowsMenu = win
    }
}

let app = NSApplication.shared
let delegate = MainActor.assumeIsolated { AppDelegate() }
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
