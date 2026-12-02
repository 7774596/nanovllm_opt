from collections import OrderedDict


class OrderedQueue:
    """Unique keys in deque order, with constant-time removal by key."""

    def __init__(self, values=()):
        self.entries = OrderedDict.fromkeys(values)

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def append(self, value):
        self.entries[value] = None

    def popleft(self):
        return self.entries.popitem(last=False)[0]

    def pop(self):
        return self.entries.popitem()[0]

    def remove(self, value):
        del self.entries[value]

    def extendleft(self, values):
        for value in values:
            self.entries[value] = None
            self.entries.move_to_end(value, last=False)
