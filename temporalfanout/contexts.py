class ContextTable:
    def __init__(self):
        self._ids = {}
        self._items = []

    def add(self, context):
        if context not in self._ids:
            self._ids[context] = len(self._items)
            self._items.append(context)
        return self._ids[context]

    def __getitem__(self, index):
        return self._items[index]

    def freeze(self):
        return tuple(self._items)
