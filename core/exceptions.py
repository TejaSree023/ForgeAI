class ForgeAIError(Exception):
    """Base exception for ForgeAI failures."""


class DocumentProcessingError(ForgeAIError):
    pass


class LLMUnavailableError(ForgeAIError):
    pass


class AgentConfigurationError(ForgeAIError):
    pass

