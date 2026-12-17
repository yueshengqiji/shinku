"""真实 HTML 引用闭包与 HTTP 静态路由；不能只检查磁盘存在或手写资源名单。"""
from html.parser import HTMLParser
from pathlib import Path

from test_angelos import env


class Resources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        value = attrs.get('src') if tag == 'script' else attrs.get('href') if tag == 'link' else None
        if value and value.startswith('/angelos/assets/'):
            self.paths.append(value)


def test_all_html_resources_reachable_with_exact_candidate_bytes(env):
    client, _, host = env
    response = client.get('/angelos')
    parser = Resources()
    parser.feed(response.text)
    assert len(parser.paths) == len(set(parser.paths))
    frontend = Path(__file__).resolve().parents[1]/'frontend/angelos'
    for path in parser.paths:
        resource = client.get(path)
        assert resource.status_code == 200, path
        assert resource.content == (frontend/path.rsplit('/', 1)[-1]).read_bytes(), path
    scripts = [path.rsplit('/', 1)[-1] for path in parser.paths if path.endswith('.js')]
    required = {'session-state.js', 'model-selection.js', 'turn-view.js', 'messages.js', 'notifications.js',
                'history.js', 'history-controller.js', 'presentation.js', 'artifact-view.js'}
    assert required <= set(scripts)
    for name in required | {'workspace.js', 'context.js', 'sessions.js'}:
        assert scripts.index(name) < scripts.index('app.js')
    for before, after in [('history.js', 'history-controller.js'), ('session-state.js', 'history-controller.js'),
                          ('presentation.js', 'activity.js'), ('artifact-view.js', 'turn-view.js')]:
        assert scripts.index(before) < scripts.index(after)
    assert client.get('/angelos/assets/unknown-e1.js').status_code == 404
    assert host.preparations == host.tool.calls == 0
