"""Explainable rule-based agent controller for MediAssist AI."""


class MedicalAgent:
    """Routes a question to emergency guidance, topic listing, or RAG."""

    def __init__(self, rag):
        self.rag = rag

    def detect_emergency(self, query: str) -> bool:
        """Conservative keyword screen; not a validated triage tool."""
        text = query.lower()

        emergency_phrases = [
            "chest pain",
            "chest pressure",
            "difficulty breathing",
            "trouble breathing",
            "shortness of breath",
            "cannot breathe",
            "can't breathe",
            "stopped breathing",
            "choking",
            "seizure",
            "unconscious",
            "not responding",
            "face drooping",
            "sudden weakness",
            "one-sided weakness",
            "difficulty speaking",
            "trouble speaking",
            "sudden vision loss",
            "fainting",
            "vomiting blood",
            "black sticky stool",
            "sudden severe stomach pain",
            "severe abdominal pain",
            "coughing up blood and difficulty breathing",
        ]

        if any(phrase in text for phrase in emergency_phrases):
            return True

        if "fever" in text and ("stiff neck" in text or "neck stiffness" in text):
            return True

        if "headache" in text and any(term in text for term in (
            "sudden severe", "severe sudden", "worst headache"
        )):
            return True

        if "head injury" in text and any(term in text for term in (
            "passed out", "fainted", "confused", "unconscious"
        )):
            return True

        return False

    def identify_intent(self, query: str) -> str:
        text = query.lower()

        topic_patterns = {
            "headache": ("headache", "headaches", "migraine", "migraine"),
            "fatigue": ("fatigue", "tired", "tiredness", "exhausted", "exhaustion"),
            "cough": ("cough", "coughing", "coughed"),
            "common_cold": ("common cold", "cold symptoms", "runny nose", "blocked nose", "sneezing", "sore throat"),
            "fever_adults": ("fever", "high temperature", "temperature in adults"),
            "stomach_ache": ("stomach ache", "stomach pain", "abdominal pain", "tummy pain", "belly pain", "indigestion"),
            "insomnia": ("insomnia", "sleep problems", "sleeping problems", "cannot sleep", "can't sleep", "sleepless", "fall asleep"),
            "emergency_information": ("emergency", "danger signs", "warning signs"),
        }

        for topic, phrases in topic_patterns.items():
            if any(phrase in text for phrase in phrases):
                return topic

        return "general_health_question"

    def is_topic_list_request(self, query: str) -> bool:
        text = query.lower()
        markers = (
            "available topics",
            "what topics",
            "which topics",
            "knowledge base topics",
            "what can you answer",
            "what can you help",
        )
        return any(marker in text for marker in markers)

    def run(self, query: str) -> dict:
        trace = ["Received the user's question"]

        trace.append("Checking for potential emergency warning phrases")
        if self.detect_emergency(query):
            trace.append("Emergency phrase detected; prioritizing safety guidance")
            return {
                "action": "emergency_guidance",
                "intent": "possible_emergency",
                "documents": [],
                "trace": trace,
            }

        if self.is_topic_list_request(query):
            trace.append("Recognized a request for the knowledge-base topic list")
            return {
                "action": "list_topics",
                "intent": "knowledge_base_overview",
                "documents": [],
                "trace": trace,
            }

        intent = self.identify_intent(query)
        trace.append(f"Identified the broad topic: {intent}")
        trace.append("Searching the local FAISS medical knowledge base")

        documents = self.rag.retrieve(query, top_k=3)

        if not documents:
            trace.append("No sufficiently relevant passages passed the retrieval filters")
            return {
                "action": "no_relevant_information",
                "intent": intent,
                "documents": [],
                "trace": trace,
            }

        trace.append(f"Retrieved {len(documents)} relevant passage(s)")
        trace.append("Passing retrieved passages to the language model")
        return {
            "action": "generate_answer",
            "intent": intent,
            "documents": documents,
            "trace": trace,
        }
