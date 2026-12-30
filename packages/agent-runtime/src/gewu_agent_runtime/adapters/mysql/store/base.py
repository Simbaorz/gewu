"""Shared base state and hydration helper for the SQLAlchemy Runtime store."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gewu_agent_runtime.domain import ConversationMessage
from gewu_agent_runtime.persistence.protected import ProtectedPayloadCipher, hydrated_message


class SqlAlchemyStoreBase:
    """Shared session factory and payload encryption settings for store mixins."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        *,
        protected_payload_cipher: ProtectedPayloadCipher | None = None,
        encrypt_protected_payloads: bool = False,
        encrypt_compactions: bool = False,
    ) -> None:
        if (encrypt_protected_payloads or encrypt_compactions) and protected_payload_cipher is None:
            raise ValueError("Enabled Runtime encryption requires a protected payload cipher.")
        self._sessions = sessions
        self._protected_payload_cipher = protected_payload_cipher
        self._encrypt_protected_payloads = encrypt_protected_payloads
        self._encrypt_compactions = encrypt_compactions

    def _hydrate_message(self, message: ConversationMessage) -> ConversationMessage:
        return hydrated_message(message, self._protected_payload_cipher)
