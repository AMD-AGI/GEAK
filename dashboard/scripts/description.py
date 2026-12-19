"""Keep GitHub's description structure as text and a small set of formatting elements."""
from html.parser import HTMLParser


class Description(HTMLParser):
    tags = set("p h1 h2 h3 h4 h5 h6 ul ol li pre code blockquote strong em b i table thead tbody tr td th br".split())

    def __init__(self):
        super().__init__()
        self.stack = [[]]

    def handle_starttag(self, tag, attrs):
        if tag == "img":
            self.handle_data(dict(attrs).get("alt") or "")
        if tag not in self.tags:
            return
        node = [tag]
        self.stack[-1].append(node)
        if tag != "br":
            self.stack.append(node)

    def handle_endtag(self, tag):
        if tag not in self.tags:
            return
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, text):
        self.stack[-1].append(text)


def description_blocks(html):
    parser = Description()
    parser.feed(html or "")
    parser.close()
    return parser.stack[0]
