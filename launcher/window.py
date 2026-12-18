"""Native Linux window. Run by the system interpreter for access to GTK."""

import sys

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import Gtk, WebKit2

url = sys.stdin.read()
window = Gtk.Window(title="Parallax Launcher")
window.set_default_size(990, 790)
view = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())


def navigation(view, decision, kind):
    if kind in (
        WebKit2.PolicyDecisionType.NAVIGATION_ACTION,
        WebKit2.PolicyDecisionType.NEW_WINDOW_ACTION,
    ):
        uri = decision.get_navigation_action().get_request().get_uri()
        if not uri.startswith(url.split("#")[0]):
            decision.ignore()
            if uri.startswith(("http://127.0.0.1:", "https://")):
                Gtk.show_uri_on_window(window, uri, 0)
            return True
    return False


def closing(*args):
    prompt = Gtk.MessageDialog(
        transient_for=window,
        modal=True,
        buttons=Gtk.ButtonsType.OK_CANCEL,
        text="Close the launcher and stop its Parallax server?",
    )
    prompt.format_secondary_text("Any active match on this server will be interrupted.")
    close = prompt.run() == Gtk.ResponseType.OK
    prompt.destroy()
    return not close


view.connect("decide-policy", navigation)
window.add(view)
window.connect("delete-event", closing)
window.connect("destroy", Gtk.main_quit)
window.show_all()
view.load_uri(url)
Gtk.main()
