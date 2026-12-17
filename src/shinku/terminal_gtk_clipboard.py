"""在系统 Python 中读取 GTK 选区，将 MIME 类型与有界的原始数据交给终端。"""
import sys


def read_selection(atom_name="CLIPBOARD"):
    try:
        import gi
        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
        from gi.repository import Gdk, Gtk
    except (ValueError, ImportError):
        return 2
    if not Gtk.init_check()[0]:
        return 2
    selection = Gtk.Clipboard.get(Gdk.Atom.intern(atom_name, False))
    ok, targets = selection.wait_for_targets()
    offered = {target.name() for target in targets} if ok else set()
    # 文件管理器若提供复制标记，优先读原件；浏览器同时提供链接与图片时优先读像素。
    for mime in ('x-special/gnome-copied-files', 'image/png', 'image/jpeg', 'image/webp',
                 'image/gif', 'text/uri-list'):
        if mime not in offered:
            continue
        data = selection.wait_for_contents(Gdk.Atom.intern(mime, False))
        if data is None or data.get_length() < 1:
            continue
        is_image = mime.startswith('image/')
        limit = 4 * 1024 * 1024 if is_image else 64 * 1024
        if data.get_length() > limit:
            return 4 if is_image else 5
        sys.stdout.buffer.write(mime.encode('ascii') + b'\n' + data.get_data())
        return 0
    return 3


if __name__ == "__main__":
    raise SystemExit(read_selection(sys.argv[1] if len(sys.argv) == 2 else "CLIPBOARD"))
