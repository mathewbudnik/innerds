// Open a page in WebKit, the engine of Safari and of every browser on an iPhone, and take pictures of it.
//   swiftc -swift-version 5 -O tools/webkit-shot.swift -o <somewhere>/webkit-shot
//   webkit-shot <url> <width> <height> <out prefix> ["js to run before the next picture" ...]
// Writes <prefix>-0.png once the model stands still (a page without one: once it is loaded), then one picture after each snippet. Prints what the page
// logs as errors or warnings, and ends with 1 if there was an error or the page never settled.
import AppKit
import WebKit

let args = CommandLine.arguments
if args.count < 5 { print("usage: webkit-shot <url> <width> <height> <out prefix> [js ...]"); exit(2) }
let url = URL(string: args[1])!, w = Double(args[2])!, h = Double(args[3])!
var failed = false

final class Runner: NSObject, WKScriptMessageHandler, WKNavigationDelegate {
    let view: WKWebView, window: NSWindow
    override init() {
        let c = WKWebViewConfiguration()
        let listen = """
        const say = (k, a) => window.webkit.messageHandlers.log.postMessage(k + ': ' + a.map((x) => x && x.stack ? x.message + ' ' + x.stack : String(x)).join(' ').slice(0, 600));
        for (const k of ['error', 'warn']) { const old = console[k]; console[k] = (...a) => { say(k, a); old.apply(console, a); }; }
        addEventListener('error', (e) => say('error', [e.message || ('could not load ' + (e.target && (e.target.src || e.target.href)))]), true);
        addEventListener('unhandledrejection', (e) => say('error', [e.reason]));
        """
        c.userContentController.addUserScript(WKUserScript(source: listen, injectionTime: .atDocumentStart, forMainFrameOnly: false))
        c.websiteDataStore = .nonPersistent()
        view = WKWebView(frame: NSRect(x: 0, y: 0, width: w, height: h), configuration: c)
        window = NSWindow(contentRect: NSRect(x: 40, y: 40, width: w, height: h), styleMask: [.borderless], backing: .buffered, defer: false)
        super.init()
        c.userContentController.add(self, name: "log")
        view.navigationDelegate = self
        view.setValue(false, forKey: "windowOcclusionDetectionEnabled")   // it lies under the desktop picture: keep drawing
        window.contentView = view
        window.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.desktopWindow)) - 1)
        window.orderBack(nil)
    }
    func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage) {
        let s = "\(m.body)"; print("  page " + s); if s.hasPrefix("error") { failed = true }
    }
    func webView(_ v: WKWebView, didFail n: WKNavigation!, withError e: Error) { print("error: \(e)"); failed = true }
    func webView(_ v: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) { print("error: \(e)"); exit(1) }
    func js(_ s: String) async -> Any? {
        do { return try await view.evaluateJavaScript(s) } catch { print("  js failed: \(error)"); failed = true; return nil }
    }
    func settle() async {
        for _ in 0..<160 {
            try? await Task.sleep(nanoseconds: 250_000_000)
            if (await js("window.__explorer ? !!window.__explorer.state().settled : location.protocol !== 'about:' && document.readyState === 'complete' && !document.querySelector('.ex')")) as? Bool == true {
                try? await Task.sleep(nanoseconds: 500_000_000); return
            }
        }
        print("error: never settled"); failed = true
    }
    func picture(_ file: String) async {
        do {
            let image = try await view.takeSnapshot(configuration: nil)
            guard let t = image.tiffRepresentation, let b = NSBitmapImageRep(data: t), let p = b.representation(using: .png, properties: [:]) else { return }
            try p.write(to: URL(fileURLWithPath: file)); print("wrote \(file) \(b.pixelsWide)x\(b.pixelsHigh)")
        } catch { print("error: no picture, \(error)"); failed = true }
    }
    func run() async {
        let t = Date()
        view.load(URLRequest(url: url))
        await settle()
        print(String(format: "settled after %.1f s;", Date().timeIntervalSince(t)), (await js("navigator.userAgent")) ?? "")
        await picture(args[4] + "-0.png")
        for (i, s) in args.dropFirst(5).enumerated() {
            if let r = await js(s) { print("  ->", String(describing: r).prefix(1200)) }
            await settle()
            await picture(args[4] + "-\(i + 1).png")
        }
        exit(failed ? 1 : 0)
    }
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let runner = Runner()
Task { @MainActor in await runner.run() }
app.run()
