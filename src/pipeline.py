
import json
import logging
import re
import time

from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.philips_agent.agent import root_agent
from src.philips_agent.guardrail_agent import guardrail_agent
from src.philips_agent.retrieval_evaluator_agent import (
    retrieval_evaluator_agent
)
from src.philips_agent.chat import structure_response

from src.manual_rag import (
    retrieve_manual_chunks,
    generate_answer_from_chunks
)


logger = logging.getLogger("PhilipsRAG")

APP_NAME = "philips_healthcare_rag"
GUARDRAIL_APP_NAME = "philips_guardrail_app"
EVALUATOR_APP_NAME = "philips_retrieval_evaluator_app"

USER_ID = "streamlit_user"

MAX_RETRIEVAL_ATTEMPTS = 3


class PhilipsRAGPipeline:

    def __init__(self):

        # Persistent session service for conversational query rewriting.
        self.session_service = InMemorySessionService()

        # Isolated sessions for the guardrail.
        self.guardrail_session_service = InMemorySessionService()

        # Isolated sessions for retrieval evaluation.
        self.evaluator_session_service = InMemorySessionService()

        # Query Rewriter Runner.
        self.runner = Runner(
            agent=root_agent,
            app_name=APP_NAME,
            session_service=self.session_service
        )

        # Query Guardrail Runner.
        self.guardrail_runner = Runner(
            agent=guardrail_agent,
            app_name=GUARDRAIL_APP_NAME,
            session_service=self.guardrail_session_service
        )

        # Retrieval Evaluator Runner.
        self.evaluator_runner = Runner(
            agent=retrieval_evaluator_agent,
            app_name=EVALUATOR_APP_NAME,
            session_service=self.evaluator_session_service
        )

        logger.info("Philips RAG pipeline initialized.")

    # =====================================================
    # SESSION MANAGEMENT
    # =====================================================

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

    async def get_conversation_context(self, session_id):

        session = await self.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id
        )

        if not session or not session.events:
            return ""

        conversation_messages = []

        for event in session.events[-10:]:

            if not event.content or not event.content.parts:
                continue

            message = "\n".join(
                part.text
                for part in event.content.parts
                if part.text
            ).strip()

            if not message:
                continue

            if event.author == "user":
                role = "User"

            elif event.author == root_agent.name:
                role = "Assistant"

            else:
                continue

            conversation_messages.append(
                f"{role}: {message}"
            )

        return "\n".join(conversation_messages)

    async def save_user_message(
        self,
        session_id,
        message
    ):

        session = await self.session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id
        )

        if session is None:
            raise ValueError(
                f"Session not found: {session_id}"
            )

        event = Event(
            author="user",
            content=types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=message)
                ]
            )
        )

        await self.session_service.append_event(
            session,
            event
        )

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

        if session is None:
            raise ValueError(
                f"Session not found: {session_id}"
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

    # =====================================================
    # COMMON HELPERS
    # =====================================================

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

    # =====================================================
    # QUERY GUARDRAIL OUTPUT VALIDATION
    # =====================================================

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

        result["decision"] = (
            result["decision"].strip().upper()
        )

        if result["decision"] not in [
            "ALLOW",
            "CLARIFY",
            "REJECT"
        ]:
            raise ValueError(
                f"Invalid guardrail decision: {result['decision']}"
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
                    "Guardrail response cannot be empty."
                )

            result["response"] = result["response"].strip()

        return result

    # =====================================================
    # QUERY REWRITER OUTPUT VALIDATION
    # =====================================================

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

        if not isinstance(
            result["needs_clarification"],
            bool
        ):
            raise ValueError(
                "needs_clarification must be a boolean."
            )

        if "product_names" not in result:

            result["product_names"] = (
                [result["product_name"]]
                if result["product_name"]
                else []
            )

        if not isinstance(result["product_names"], list):
            raise ValueError(
                "product_names must be a list."
            )

        if not all(
            isinstance(name, str)
            for name in result["product_names"]
        ):
            raise ValueError(
                "Every product name must be a string."
            )

        result["product_names"] = list(
            dict.fromkeys(
                name.strip()
                for name in result["product_names"]
                if name.strip()
            )
        )

        if result["standalone_query"] is not None:
            if not isinstance(result["standalone_query"], str):
                raise ValueError(
                    "standalone_query must be a string or null."
                )

        if result["topic"] is not None:
            if not isinstance(result["topic"], str):
                raise ValueError(
                    "topic must be a string or null."
                )

        return result

    # =====================================================
    # RETRIEVAL EVALUATOR OUTPUT VALIDATION
    # =====================================================

    def parse_evaluator_output(
        self,
        raw_output,
        retrieved_chunks
    ):

        result = self.parse_json_output(raw_output)

        if not isinstance(result, dict):
            raise ValueError(
                "Evaluator output must be a JSON object."
            )

        required_fields = [
            "is_relevant",
            "reason",
            "relevant_chunk_indices",
            "retry_query"
        ]

        for field in required_fields:

            if field not in result:
                raise ValueError(
                    f"Missing evaluator field: {field}"
                )

        if not isinstance(result["is_relevant"], bool):
            raise ValueError(
                "is_relevant must be a boolean."
            )

        if not isinstance(result["reason"], str):
            raise ValueError(
                "Evaluator reason must be a string."
            )

        if not isinstance(
            result["relevant_chunk_indices"],
            list
        ):
            raise ValueError(
                "relevant_chunk_indices must be a list."
            )

        indices = result["relevant_chunk_indices"]

        if not all(
            isinstance(index, int) and not isinstance(index, bool)
            for index in indices
        ):
            raise ValueError(
                "Chunk indices must be integers."
            )

        if len(indices) != len(set(indices)):
            raise ValueError(
                "Duplicate chunk indices returned by evaluator."
            )

        for index in indices:

            if index < 0 or index >= len(retrieved_chunks):
                raise ValueError(
                    f"Invalid retrieved chunk index: {index}"
                )

        if result["is_relevant"]:

            if not indices:
                raise ValueError(
                    "Relevant evaluation must contain relevant chunk indices."
                )

            if result["retry_query"] is not None:
                raise ValueError(
                    "retry_query must be null when retrieval is relevant."
                )

        else:

            if not isinstance(result["retry_query"], str):
                raise ValueError(
                    "retry_query must be a string when retrieval is irrelevant."
                )

            if not result["retry_query"].strip():
                raise ValueError(
                    "retry_query cannot be empty."
                )

        result["reason"] = result["reason"].strip()

        if not result["reason"]:
            raise ValueError(
                "Evaluator reason cannot be empty."
            )

        return result

    # =====================================================
    # STEP 1: QUERY GUARDRAIL
    # =====================================================

    async def run_guardrail(
        self,
        user_query,
        conversation_context
    ):

        stage_start = time.perf_counter()

        logger.info("QUERY GUARDRAIL | STARTED")

        session = await self.guardrail_session_service.create_session(
            app_name=GUARDRAIL_APP_NAME,
            user_id=USER_ID
        )

        guardrail_input = {
            "user_query": user_query,
            "conversation_context": conversation_context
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

        try:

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

            result = self.parse_guardrail_output(
                raw_output
            )

            logger.info(
                "QUERY GUARDRAIL | COMPLETED | Decision: %s | Duration: %.2f seconds",
                result["decision"],
                time.perf_counter() - stage_start
            )

            return result

        except Exception:

            logger.exception(
                "QUERY GUARDRAIL | FAILED"
            )

            raise

    # =====================================================
    # STEP 2: QUERY REWRITER
    # =====================================================

    async def rewrite_query(
        self,
        session_id,
        question
    ):

        stage_start = time.perf_counter()

        logger.info("QUERY REWRITING | STARTED")

        message = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=question)
            ]
        )

        raw_output = None

        try:

            async for event in self.runner.run_async(
                user_id=USER_ID,
                session_id=session_id,
                new_message=message
            ):

                if event.is_final_response():
                    raw_output = self.extract_text(event)

            if not raw_output:
                raise ValueError(
                    "Query rewriter did not return an output."
                )

            result = self.parse_rewriter_output(
                raw_output
            )

            logger.info(
                "QUERY REWRITING | COMPLETED | Duration: %.2f seconds",
                time.perf_counter() - stage_start
            )

            return result

        except Exception:

            logger.exception(
                "QUERY REWRITING | FAILED"
            )

            raise

    # =====================================================
    # STEP 3: MANUAL RETRIEVAL
    # =====================================================

    def retrieve_chunks(
        self,
        query,
        product_names
    ):

        logger.info(
            "MANUAL RETRIEVAL | Query: %s | Products: %s",
            query,
            product_names or "Not specified"
        )

        product_name = (
            product_names[0]
            if len(product_names) == 1
            else None
        )

        retrieved_chunks = retrieve_manual_chunks(
            question=query,
            product_name=product_name,
            product_names=product_names or None,
            top_k=5
        )

        if not isinstance(retrieved_chunks, list):
            raise TypeError(
                "retrieve_manual_chunks must return a list."
            )

        logger.info(
            "MANUAL RETRIEVAL | Retrieved %d chunks",
            len(retrieved_chunks)
        )

        return retrieved_chunks

    # =====================================================
    # STEP 4: RETRIEVAL RELEVANCE EVALUATION
    # =====================================================

    async def evaluate_retrieval(
        self,
        standalone_query,
        product_names,
        retrieved_chunks
    ):

        stage_start = time.perf_counter()

        logger.info(
            "RETRIEVAL EVALUATION | STARTED"
        )

        session = await self.evaluator_session_service.create_session(
            app_name=EVALUATOR_APP_NAME,
            user_id=USER_ID
        )

        evaluator_chunks = []

        for index, chunk in enumerate(retrieved_chunks):

            evaluator_chunks.append({
                "index": index,
                "text": chunk.get("text", ""),
                "product_name": chunk.get("product_name"),
                "source": chunk.get("source_file"),
                "page": chunk.get("page_number"),
                "document_type": chunk.get("document_type"),
                "similarity_score": chunk.get("similarity_score")
            })

        evaluator_input = {
            "standalone_query": standalone_query,
            "product_names": product_names,
            "retrieved_chunks": evaluator_chunks
        }

        message = types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=json.dumps(
                        evaluator_input,
                        ensure_ascii=False
                    )
                )
            ]
        )

        raw_output = None

        try:

            async for event in self.evaluator_runner.run_async(
                user_id=USER_ID,
                session_id=session.id,
                new_message=message
            ):

                if event.is_final_response():
                    raw_output = self.extract_text(event)

            if not raw_output:
                raise ValueError(
                    "Retrieval evaluator did not return an output."
                )

            result = self.parse_evaluator_output(
                raw_output,
                retrieved_chunks
            )

            logger.info(
                "RETRIEVAL EVALUATION | COMPLETED | Relevant: %s | Duration: %.2f seconds",
                result["is_relevant"],
                time.perf_counter() - stage_start
            )

            return result

        except Exception:

            logger.exception(
                "RETRIEVAL EVALUATION | FAILED"
            )

            raise

    # =====================================================
    # STEP 5: RETRIEVAL RETRY OR ACCEPTANCE
    # =====================================================

    async def retrieve_with_evaluation(
        self,
        standalone_query,
        product_names
    ):

        current_query = standalone_query
        retrieval_history = []

        for attempt in range(1, MAX_RETRIEVAL_ATTEMPTS + 1):

            logger.info(
                "RETRIEVAL ATTEMPT %d/%d | Query: %s",
                attempt,
                MAX_RETRIEVAL_ATTEMPTS,
                current_query
            )

            retrieved_chunks = self.retrieve_chunks(
                query=current_query,
                product_names=product_names
            )

            if not retrieved_chunks:

                evaluation = {
                    "is_relevant": False,
                    "reason": "No manual chunks were retrieved.",
                    "relevant_chunk_indices": [],
                    "retry_query": current_query
                }

            else:

                # Evaluate against the query used for this attempt.
                evaluation = await self.evaluate_retrieval(
                    standalone_query=current_query,
                    product_names=product_names,
                    retrieved_chunks=retrieved_chunks
                )

            retrieval_history.append({
                "attempt": attempt,
                "query": current_query,
                "retrieved_count": len(retrieved_chunks),
                "evaluation": evaluation
            })

            logger.info(
                "RETRIEVAL ATTEMPT %d | Relevant: %s | Reason: %s",
                attempt,
                evaluation["is_relevant"],
                evaluation["reason"]
            )

            # Relevant evidence found.
            if evaluation["is_relevant"]:

                relevant_indices = set(
                    evaluation["relevant_chunk_indices"]
                )

                relevant_chunks = [
                    chunk
                    for index, chunk in enumerate(retrieved_chunks)
                    if index in relevant_indices
                ]

                return {
                    "success": True,
                    "chunks": relevant_chunks,
                    "retrieval_history": retrieval_history,
                    "attempts": attempt,
                    "final_query": current_query
                }

            # No more retries available.
            if attempt == MAX_RETRIEVAL_ATTEMPTS:
                break

            retry_query = evaluation["retry_query"]

            # Avoid repeating an identical retrieval.
            if (
                retry_query.strip().casefold()
                == current_query.strip().casefold()
            ):

                logger.warning(
                    "RETRIEVAL RETRY STOPPED | Suggested query is unchanged."
                )

                break

            current_query = retry_query.strip()

        logger.warning(
            "RETRIEVAL FAILED | No sufficiently relevant evidence found."
        )

        return {
            "success": False,
            "chunks": [],
            "retrieval_history": retrieval_history,
            "attempts": len(retrieval_history),
            "final_query": current_query
        }

    # =====================================================
    # STEP 6: RAG ANSWER GENERATION
    # =====================================================

    def generate_answer(
        self,
        standalone_query,
        relevant_chunks,
        product_names
    ):

        logger.info(
            "RAG ANSWER GENERATION | STARTED"
        )

        product_name = (
            product_names[0]
            if len(product_names) == 1
            else None
        )

        rag_result = generate_answer_from_chunks(
            question=standalone_query,
            retrieved_chunks=relevant_chunks,
            product_name=product_name,
            product_names=product_names or None
        )

        if not isinstance(rag_result, dict):
            raise TypeError(
                "generate_answer_from_chunks must return a dictionary."
            )

        if not rag_result.get("answer"):
            raise ValueError(
                "RAG answer generation returned an empty answer."
            )

        logger.info(
            "RAG ANSWER GENERATION | COMPLETED"
        )

        return rag_result

    # =====================================================
    # STEP 7: RESPONSE STRUCTURING
    # =====================================================

    async def structure_answer(self, raw_answer):

        stage_start = time.perf_counter()

        logger.info(
            "RESPONSE STRUCTURING | STARTED"
        )

        try:

            structured_answer = await structure_response(
                raw_answer
            )

            if not structured_answer:
                raise ValueError(
                    "Response structuring returned an empty answer."
                )

            logger.info(
                "RESPONSE STRUCTURING | COMPLETED | Duration: %.2f seconds",
                time.perf_counter() - stage_start
            )

            return structured_answer, False

        except Exception:

            logger.exception(
                "RESPONSE STRUCTURING FAILED | Using original RAG answer."
            )

            return raw_answer, True

    # =====================================================
    # COMPLETE PIPELINE
    # =====================================================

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

            # =============================================
            # STEP 1: QUERY GUARDRAIL
            # =============================================

            conversation_context = (
                await self.get_conversation_context(session_id)
            )

            guardrail_result = await self.run_guardrail(
                user_query=question,
                conversation_context=conversation_context
            )

            decision = guardrail_result["decision"]

            logger.info(
                "GUARDRAIL DECISION: %s | Reason: %s",
                decision,
                guardrail_result["reason"]
            )

            if decision in ["CLARIFY", "REJECT"]:

                answer = guardrail_result["response"]

                # The rewriter will not run for this request.
                # Save the user message here so context is preserved.
                await self.save_user_message(
                    session_id,
                    question
                )

                await self.save_assistant_message(
                    session_id,
                    answer
                )

                return {
                    "status": decision,
                    "answer": answer,
                    "guardrail": guardrail_result,
                    "rag_result": None
                }

            # =============================================
            # STEP 2: QUERY REWRITER
            # =============================================

            rewrite = await self.rewrite_query(
                session_id=session_id,
                question=question
            )

            # The ADK rewriter runner has already stored the
            # user question in the conversation session.

            if rewrite["needs_clarification"]:

                answer = (
                    rewrite["clarification_question"]
                    or "Could you clarify your question?"
                )

                await self.save_assistant_message(
                    session_id,
                    answer
                )

                return {
                    "status": "CLARIFY",
                    "answer": answer,
                    "rewrite": rewrite,
                    "guardrail": guardrail_result,
                    "rag_result": None
                }

            standalone_query = rewrite["standalone_query"]

            if (
                not isinstance(standalone_query, str)
                or not standalone_query.strip()
            ):
                raise ValueError(
                    "Rewriter did not produce a valid standalone query."
                )

            standalone_query = standalone_query.strip()

            product_names = rewrite["product_names"]

            # Apply explicit product selection from the UI.
            if product_filter:
                product_names = [product_filter]

            product_names = list(
                dict.fromkeys(product_names)
            )

            logger.info(
                "REWRITTEN QUERY: %s | PRODUCTS: %s | TOPIC: %s",
                standalone_query,
                product_names or "Not specified",
                rewrite["topic"] or "Not specified"
            )

            # =============================================
            # STEP 3, 4, 5:
            # RETRIEVAL + EVALUATION + RETRIES
            # =============================================

            retrieval_result = await self.retrieve_with_evaluation(
                standalone_query=standalone_query,
                product_names=product_names
            )

            if not retrieval_result["success"]:

                answer = (
                    "I could not find sufficiently relevant information "
                    "in the available Philips product manuals to answer "
                    "your question. Please try rephrasing your question "
                    "or providing more details."
                )

                await self.save_assistant_message(
                    session_id,
                    answer
                )

                logger.info(
                    "PIPELINE COMPLETED | Status: INSUFFICIENT_EVIDENCE | "
                    "Attempts: %d",
                    retrieval_result["attempts"]
                )

                return {
                    "status": "INSUFFICIENT_EVIDENCE",
                    "answer": answer,
                    "rewrite": rewrite,
                    "guardrail": guardrail_result,
                    "retrieval": retrieval_result,
                    "rag_result": None
                }

            relevant_chunks = retrieval_result["chunks"]

            # =============================================
            # STEP 6: RAG ANSWER GENERATION
            # =============================================

            rag_result = self.generate_answer(
                standalone_query=standalone_query,
                relevant_chunks=relevant_chunks,
                product_names=product_names
            )

            raw_answer = rag_result["answer"]

            # =============================================
            # STEP 7: RESPONSE STRUCTURING
            # =============================================

            final_answer, structuring_fallback = (
                await self.structure_answer(raw_answer)
            )

            # =============================================
            # SAVE FINAL ASSISTANT RESPONSE
            # =============================================

            await self.save_assistant_message(
                session_id,
                final_answer
            )

            total_duration = (
                time.perf_counter() - request_start
            )

            logger.info(
                "PIPELINE COMPLETED | Status: ANSWERED | "
                "Retrieval attempts: %d | "
                "Structuring fallback: %s | "
                "Duration: %.2f seconds",
                retrieval_result["attempts"],
                structuring_fallback,
                total_duration
            )

            return {
                "status": "ANSWERED",
                "answer": final_answer,
                "raw_answer": raw_answer,
                "rewrite": rewrite,
                "guardrail": guardrail_result,
                "retrieval": retrieval_result,
                "rag_result": rag_result,
                "structuring_fallback": structuring_fallback
            }

        except Exception:

            logger.exception(
                "PIPELINE REQUEST FAILED | Duration: %.2f seconds",
                time.perf_counter() - request_start
            )

            raise
