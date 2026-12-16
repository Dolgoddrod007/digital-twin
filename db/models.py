from sqlalchemy import Boolean, Column, Float, Integer, Text, DateTime, ForeignKey, UniqueConstraint, func
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector

Base = declarative_base()

class TwinProfile(Base):
    __tablename__ = "twin_profiles"
    id = Column(Integer, primary_key=True)
    name = Column(Text, nullable=False)
    status = Column(Text, default="draft")  # draft / active / locked
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # новые поля расписания угасания
    current_state = Column(Text, default="SETUP")        # SETUP/ACTIVE/FADING/FAREWELL/LOCKED
    schedule_position = Column(Float, default=0.0)       # s — прошедшие дни тестового расписания
    availability_effective = Column(Float, nullable=False, default=1.0, server_default="1.0")
    activated_at = Column(DateTime(timezone=True))       # когда перешёл в ACTIVE
    last_interaction_at = Column(DateTime(timezone=True)) # последнее сообщение пользователя
    # NULL keeps the previous seven-day policy; new profiles store a snapshot.
    fading_policy_json = Column(Text)

class TwinAttribute(Base):
    __tablename__ = "twin_attributes"
    id = Column(Integer, primary_key=True)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="CASCADE"))
    block = Column(Text, nullable=False)          # style / character / worldview / fundamental
    attribute_key = Column(Text, nullable=False)  # speech_length, humor_type, ...
    raw_answer = Column(Text)
    normalized_value = Column(Text)               # JSON-строка для массивов
    prompt_fragment = Column(Text)                # готовый фрагмент для системного промпта

class TwinValue(Base):
    __tablename__ = "twin_values"
    id = Column(Integer, primary_key=True)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="CASCADE"))
    kind = Column(Text, nullable=False)   # value / despised
    item = Column(Text, nullable=False)   # название ценности или качества
    rank = Column(Integer)                # порядок приоритета (для ценностей)

class TwinMemory(Base):
    __tablename__ = "twin_memories"
    id = Column(Integer, primary_key=True)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="CASCADE"))
    content = Column(Text, nullable=False)
    embedding = Column(Vector(1024))
    trigger_topics = Column(Text)         # JSON-строка, например '["кризис","выбор"]'
    embedding_model = Column(Text)
    source_type = Column(Text)
    source_author = Column(Text)
    source_date = Column(Text)
    
class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="CASCADE"))
    user_id = Column(Text, nullable=False)   # ID пользователя в мессенджере (VK/MAX)
    role = Column(Text, nullable=False)      # 'user' / 'assistant'
    content = Column(Text, nullable=False)
    grief_orientation = Column(Text)
    crisis_signal = Column(Boolean)
    crisis_score = Column(Integer, nullable=False, default=0, server_default="0")
    crisis_escalated = Column(Boolean, nullable=False, default=False, server_default="false")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class OutboxMessage(Base):
    __tablename__ = "outbox"
    id = Column(Integer, primary_key=True)
    channel = Column(Text, nullable=False)
    recipient_id = Column(Text, nullable=False)
    content = Column(Text, nullable=False)
    deliver_at = Column(DateTime(timezone=True), nullable=False)
    status = Column(Text, nullable=False, default="pending", server_default="pending")
    attempts = Column(Integer, nullable=False, default=0, server_default="0")
    claimed_at = Column(DateTime(timezone=True))
    sent_at = Column(DateTime(timezone=True))
    last_error = Column(Text)
    telegram_placeholder_message_id = Column(Integer)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="SET NULL"))
    is_crisis = Column(Boolean, nullable=False, default=False, server_default="false")
    profile_bound = Column(Boolean, nullable=False, default=False, server_default="false")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class ClientOnboarding(Base):
    __tablename__ = "client_onboarding"
    user_id = Column(Text, primary_key=True)
    channel = Column(Text, nullable=False)
    status = Column(Text, nullable=False, default="new")
    step_index = Column(Integer, nullable=False, default=0)
    answers_json = Column(Text, nullable=False, default="{}")
    conversation_text = Column("docx_content", Text)
    conversation_approved = Column("docx_approved", Integer, nullable=False, default=0)
    previous_status = Column(Text)
    consent_version = Column(Text)
    consent_signed_at = Column(DateTime(timezone=True))
    consented_fading_policy_json = Column(Text)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="SET NULL"))
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class TestTwinTemplate(Base):
    __tablename__ = "test_twin_templates"
    key = Column(Text, primary_key=True)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="RESTRICT"), nullable=False, unique=True)
    source_text = Column(Text)


class TestTwinBinding(Base):
    __tablename__ = "test_twin_bindings"
    id = Column(Integer, primary_key=True)
    user_id = Column(Text, nullable=False)
    template_key = Column(Text, ForeignKey("test_twin_templates.key", ondelete="RESTRICT"), nullable=False)
    twin_id = Column(Integer, ForeignKey("twin_profiles.id", ondelete="RESTRICT"), nullable=False, unique=True)
    __table_args__ = (UniqueConstraint("user_id", "template_key", name="uq_test_twin_user_template"),)


class TestTwinSelection(Base):
    __tablename__ = "test_twin_selections"
    user_id = Column(Text, primary_key=True)
    template_key = Column(Text, nullable=True)


class WebAccount(Base):
    __tablename__ = "web_accounts"
    id = Column(Integer, primary_key=True)
    username = Column(Text, nullable=False, unique=True)
    password_hash = Column(Text, nullable=False)
    is_active = Column(Boolean, nullable=False, default=True, server_default="true")
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class WebSession(Base):
    __tablename__ = "web_sessions"
    id = Column(Integer, primary_key=True)
    account_id = Column(
        Integer,
        ForeignKey("web_accounts.id", ondelete="CASCADE"),
        nullable=False,
    )
    token_hash = Column(Text, nullable=False, unique=True)
    csrf_hash = Column(Text, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class WebChatOperation(Base):
    __tablename__ = "web_chat_operations"
    id = Column(Integer, primary_key=True)
    account_id = Column(
        Integer,
        ForeignKey("web_accounts.id", ondelete="CASCADE"),
        nullable=False,
    )
    twin_id = Column(
        Integer,
        ForeignKey("twin_profiles.id", ondelete="CASCADE"),
        nullable=False,
    )
    operation_key = Column(Text, nullable=False)
    request_hash = Column(Text, nullable=False)
    status = Column(Text, nullable=False, default="processing", server_default="processing")
    answer = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        UniqueConstraint(
            "account_id",
            "twin_id",
            "operation_key",
            name="uq_web_chat_operation",
        ),
    )
