"""Chat-list helpers (pure Python, so they are easy to test)."""
import uuid


def new_chat(chats: dict) -> str:
    """Add an empty chat and return its id."""
    cid = uuid.uuid4().hex[:8]
    chats[cid] = {"title": "New chat", "messages": [], "pinned": False}
    return cid


def delete_chat(chats: dict, active: str, cid: str) -> str:
    """Remove chat `cid` and return the id of the chat that should be open afterwards.

    Deleting a chat that is not open never changes the open chat. Deleting the open chat
    opens its neighbour (the older chat, else the newer one); if none is left, a new one is made.
    """
    ids = list(chats)
    if cid not in chats:
        return active if active in chats else (ids[-1] if ids else new_chat(chats))
    pos = ids.index(cid)
    chats.pop(cid)
    if cid != active and active in chats:
        return active
    rest = list(chats)
    if not rest:
        return new_chat(chats)
    return rest[pos - 1] if pos > 0 else rest[0]
