from app.chats import delete_chat, new_chat


def _chats(n=3):
    chats = {}
    ids = [new_chat(chats) for _ in range(n)]
    return chats, ids


def test_deleting_another_chat_keeps_the_open_one():
    chats, (a, b, c) = _chats()
    assert delete_chat(chats, active=b, cid=a) == b
    assert list(chats) == [b, c]


def test_deleting_the_open_chat_opens_its_older_neighbour():
    chats, (a, b, c) = _chats()
    assert delete_chat(chats, active=b, cid=b) == a   # list is newest-first, so "below" = older
    assert list(chats) == [a, c]


def test_deleting_the_oldest_open_chat_opens_the_next_one():
    chats, (a, b, c) = _chats()
    assert delete_chat(chats, active=a, cid=a) == b


def test_deleting_the_last_chat_creates_a_new_one():
    chats, (a,) = _chats(1)
    new = delete_chat(chats, active=a, cid=a)
    assert new != a and list(chats) == [new] and chats[new]["messages"] == []
