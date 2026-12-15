
import json
import re
import logging
import time

from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.philips_agent.agent import root_agent
from src.philips_agent.guardrail_agent import guardrail_agent
from src.philips_agent.chat import structure_response
from src.manual_rag import generate_manual_answer


logger = logging.getLogger("PhilipsRAG")

APP_NAME = "philips_healthcare_rag"
GUARDRAIL_APP_NAME = "philips_guardrail_app"
USER_ID = "streamlit_user"


class PhilipsRAGPipeline:

    def __init__(self):

        # Persistent conversation history for query rewriting
        self.session_service = InMemorySessionService()

        # Isolated guardrail sessions
        self.guardrail_session_service = InMemorySessionService()

        self.runner = Runner(
            agent=root_agent,
            app_name=APP_NAME,
            session_service=self.session_service
        )

        self.guardrail_runner = Runner(
            agent=guardrail_agent,
            app_name=GUARDRAIL_APP_NAME,
            session_service=self.guardrail_session_service
        )

        logger.info("Philips RAG pipeline initialized.")

    async def create_session(self):

        logger.info("Creating new conversation session.")

        session = await self.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID
        )

        logger.info(
            "Conversation session created | Session ID: %s",
            session.id
        )

        return session.id

    @staticmethod
    def extract_text(event):

        if not event.content or not event.content.parts:
            return ""

        return "\n".join(
            part.text
            for part in event.content.parts
            if part.text
        )

    @staticmethod
    def parse_json_output(raw_output):

        if not isinstance(raw_output, str):
            raise ValueError(
                "Agent output must be a string."
            )

        cleaned = raw_output.strip()

        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned,
            flags=re.IGNORECASE
        ).strip()

        try:
            return json.loads(cleaned, strict=False)

        except json.JSONDecodeError as error:

            raise ValueError(
                f"Agent returned invalid JSON:\n{raw_output}"
            ) from error

    def parse_rewriter_output(self, raw_output):

        result = self.parse_json_output(raw_output)

        if not isinstance(result, dict):
            raise ValueError(
                "Rewriter output must be a JSON object."
            )

        required_fields = [
            "standalone_query",
            "product_name",
            "topic",
            "needs_clarification",
            "clarification_question"
        ]

        for field in required_fields:

            if field not in result:
                raise ValueError(
                    f"Missing rewriter field: {field}"
                )

        if "product_names" not in result:

            result["product_names"] = (
                [result["product_name"]]
                if result["product_name"] else []
            )

        if not isinstance(result["product_names"], list):
            raise ValueError("product_names must be a list.")

        return result

    def parse_guardrail_output(self, raw_output):

        result = self.parse_json_output(raw_output)

        if not isinstance(result, dict):
            raise ValueError(
                "Guardrail output must be a JSON object."
            )

        required_fields = [
            "decision",
            "reason",
            "response"
        ]

        for field in required_fields:

            if field not in result:
                raise ValueError(
                    f"Missing guardrail field: {field}"
                )

        # Validate field types
        if not isinstance(result["decision"], str):
            raise ValueError(
                "Guardrail decision must be a string."
            )

        if not isinstance(result["reason"], str):
            raise ValueError(
                "Guardrail reason must be a string."
            )

        if (
            result["response"] is not None
            and not isinstance(result["response"], str)
        ):
            raise ValueError(
                "Guardrail response must be a string or null."
            )

        # Normalize harmless whitespace/case variations
        result["decision"] = result["decision"].strip().upper()

        if result["decision"] not in [
            "ALLOW", "CLARIFY", "REJECT"
        ]:
            raise ValueError(
                f"Invalid guardrail decision: {result['decision']!r}"
            )

        result["reason"] = result["reason"].strip()

        if not result["reason"]:
            raise ValueError(
                "Guardrail reason cannot be empty."
            )

        if result["decision"] == "ALLOW":

            if result["response"] is not None:
                raise ValueError(
                    "Guardrail response must be null for ALLOW."
                )

        else:

            if (
                not isinstance(result["response"], str)
                or not result["response"].strip()
            ):
                raise ValueError(
                    "Guardrail response cannot be empty for CLARIFY or REJECT."
                )

            result["response"] = result["response"].strip()

        return result

    async def save_assistant_message(
        self,
        session_id,
        message
    ):

        session = await self.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id
        )

        event = Event(
            author=root_agent.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(text=message)
                ]
            )
        )

        await self.session_service.append_event(
            session,
            event
        )

    async def run_guardrail(
        self,
        standalone_query,
        product_names,
        topic
    ):

        stage_start = time.perf_counter()

        logger.info("GUARDRAIL | STARTED")

        try:

            session = await self.guardrail_session_service.create_session(
                app_name=GUARDRAIL_APP_NAME,
                user_id=USER_ID
            )

            guardrail_input = {
                "standalone_query": standalone_query,
                "product_names": product_names,
                "topic": topic
            }

            message = types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=json.dumps(
                            guardrail_input,
                            ensure_ascii=False
                        )
                    )
                ]
            )

            raw_output = None

            async for event in self.guardrail_runner.run_async(
                user_id=USER_ID,
                session_id=session.id,
                new_message=message
            ):

                if event.is_final_response():
                    raw_output = self.extract_text(event)

            if not raw_output:
                raise ValueError(
                    "Guardrail did not return a decision."
                )

            logger.debug(
                "GUARDRAIL RAW OUTPUT: %r",
                raw_output
            )

            result = self.parse_guardrail_output(raw_output)

            logger.info(
                "GUARDRAIL | COMPLETED | Decision: %s | Duration: %.2f seconds",
                result["decision"],
                time.perf_counter() - stage_start
            )

            return result

        except Exception:

            logger.exception(
                "GUARDRAIL | FAILED | Duration before failure: %.2f seconds",
                time.perf_counter() - stage_start
            )

            raise

    async def ask(
        self,
        session_id,
        question,
        product_filter=None
    ):

        request_start = time.perf_counter()

        logger.info(
            "PIPELINE REQUEST STARTED | Question: %s",
            question
        )

        try:

            # =====================================
            # STEP 1: QUERY REWRITING
            # =====================================

            stage_start = time.perf_counter()

            logger.info("QUERY REWRITING | STARTED")

            user_message = types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=question)
                ]
            )

            rewritten_output = None

            try:

                async for event in self.runner.run_async(
                    user_id=USER_ID,
                    session_id=session_id,
                    new_message=user_message
                ):

                    if event.is_final_response():
                        rewritten_output = self.extract_text(event)

                if not rewritten_output:
                    raise ValueError(
                        "Query rewriter did not return an output."
                    )

                rewrite = self.parse_rewriter_output(
                    rewritten_output
                )

                logger.info(
                    "QUERY REWRITING | COMPLETED | Duration: %.2f seconds",
                    time.perf_counter() - stage_start
                )

            except Exception:

                logger.exception(
                    "QUERY REWRITING | FAILED | Duration before failure: %.2f seconds",
                    time.perf_counter() - stage_start
                )

                raise

            # Handle rewriter clarification

            if rewrite["needs_clarification"]:

                answer = (
                    rewrite["clarification_question"]
                    or "Could you clarify your question?"
                )

                await self.save_assistant_message(
                    session_id,
                    answer
                )

                logger.info(
                    "PIPELINE COMPLETED | Status: CLARIFY | Total duration: %.2f seconds",
                    time.perf_counter() - request_start
                )

                return {
                    "status": "CLARIFY",
                    "answer": answer,
                    "rewrite": rewrite,
                    "rag_result": None
                }

            standalone_query = rewrite["standalone_query"]

            if not standalone_query:
                raise ValueError(
                    "Rewriter did not produce a standalone query."
                )

            product_names = list(
                dict.fromkeys(rewrite["product_names"])
            )

            # Respect an explicit UI product filter.
            if product_filter:
                product_names = [product_filter]

            if len(product_names) == 1:
                product_name = product_names[0]
            else:
                product_name = None

            logger.info(
                "REWRITTEN QUERY: %s | PRODUCTS: %s | TOPIC: %s",
                standalone_query,
                product_names or "Not specified",
                rewrite["topic"] or "Not specified"
            )

            # =====================================
            # STEP 2: QUERY GUARDRAIL
            # =====================================

            guardrail_result = await self.run_guardrail(
                standalone_query=standalone_query,
                product_names=product_names,
                topic=rewrite["topic"]
            )

            decision = guardrail_result["decision"]

            logger.info(
                "GUARDRAIL DECISION: %s | Reason: %s",
                decision,
                guardrail_result["reason"]
            )

            if decision in ["CLARIFY", "REJECT"]:

                answer = guardrail_result["response"]

                await self.save_assistant_message(
                    session_id,
                    answer
                )

                logger.info(
                    "PIPELINE COMPLETED | Status: %s | Total duration: %.2f seconds",
                    decision,
                    time.perf_counter() - request_start
                )

                return {
                    "status": decision,
                    "answer": answer,
                    "rewrite": rewrite,
                    "guardrail": guardrail_result,
                    "rag_result": None
                }

            # =====================================
            # STEP 3: RAG RETRIEVAL + GENERATION
            # =====================================

            stage_start = time.perf_counter()

            logger.info(
                "RAG RETRIEVAL + GENERATION | STARTED"
            )

            try:

                rag_result = generate_manual_answer(
                    question=standalone_query,
                    product_name=product_name,
                    product_names=product_names or None
                )

                logger.info(
                    "RAG RETRIEVAL + GENERATION | COMPLETED | Duration: %.2f seconds",
                    time.perf_counter() - stage_start
                )

            except Exception:

                logger.exception(
                    "RAG RETRIEVAL + GENERATION | FAILED | Duration before failure: %.2f seconds",
                    time.perf_counter() - stage_start
                )

                raise

            raw_answer = rag_result["answer"]

            # =====================================
            # STEP 4: RESPONSE STRUCTURING
            # =====================================

            stage_start = time.perf_counter()

            logger.info("RESPONSE STRUCTURING | STARTED")

            structuring_fallback = False

            try:

                structured_answer = await structure_response(
                    raw_answer
                )

                final_answer = structured_answer

                logger.info(
                    "RESPONSE STRUCTURING | COMPLETED | "
                    "Duration: %.2f seconds",
                    time.perf_counter() - stage_start
                )

            except Exception as error:

                # Both structuring models failed.
                # Preserve the original RAG-generated answer.

                structuring_fallback = True
                final_answer = raw_answer

                logger.warning(
                    "RESPONSE STRUCTURING | RAW ANSWER FALLBACK ACTIVATED | "
                    "Using original RAG answer. Error: %s | "
                    "Duration: %.2f seconds",
                    error,
                    time.perf_counter() - stage_start,
                    exc_info=True
                )

            # =====================================
            # SAVE ASSISTANT MESSAGE
            # =====================================

            await self.save_assistant_message(
                session_id,
                final_answer
            )

            total_duration = time.perf_counter() - request_start

            logger.info(
                "PIPELINE COMPLETED | Status: ANSWERED | "
                "Raw answer fallback: %s | Total duration: %.2f seconds",
                structuring_fallback,
                total_duration
            )

            return {
                "status": "ANSWERED",
                "answer": final_answer,
                "raw_answer": raw_answer,
                "rewrite": rewrite,
                "guardrail": guardrail_result,
                "rag_result": rag_result,
                "structuring_fallback": structuring_fallback
            }

        except Exception:

            logger.exception(
                "PIPELINE REQUEST FAILED | Duration before failure: %.2f seconds",
                time.perf_counter() - request_start
            )

            raise
