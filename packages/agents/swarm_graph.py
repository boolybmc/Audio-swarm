"""LangGraph 5-Agent Audio Swarm orchestrating ingest, synthesis, 3-Gate Critic, and mastering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from packages.agents.critic import CalibratedThreeGateCritic
from packages.club_midside_master import ClubMasterResult, master_for_club
from packages.contracts import (
    CriticVerdict,
    DJMetadataPlan,
    DSPAnalysisReport,
    GenreRecipe,
    JobTicket,
    SynthesisEngine,
    SynthesisStage,
    TrackManifest,
)
from packages.hive_mind import HiveMindStore, load_seed_recipes
from packages.mcp_dj_metadata_bridge import DJMetadataBridgeMCPServer
from packages.mcp_dsp_analyzer import analyze_track
from packages.mcp_neural_synth import ConditioningPayload, NeuralSynthMCPServer


class SwarmState(TypedDict, total=False):
    """Typed LangGraph state shared across all 5 audio production agents."""

    manifest: TrackManifest
    ticket: JobTicket
    source_audio_path: str
    work_dir: str
    engine: SynthesisEngine
    dsp_report: DSPAnalysisReport
    candidate_dsp_report: DSPAnalysisReport
    selected_recipe: GenreRecipe
    stage: SynthesisStage
    conditioning: ConditioningPayload
    synth_output_path: str
    verdict: CriticVerdict
    retry_count: int
    max_retries: int
    master_output_path: str
    metadata_plan: DJMetadataPlan
    route_decision: Literal["retry_or_promote", "finalize"]


@dataclass
class SwarmDependencies:
    """Injectable collaborators for offline deterministic runs or live cloud execution."""

    synth_server: NeuralSynthMCPServer
    critic: CalibratedThreeGateCritic
    hive_mind_store: HiveMindStore | None = None
    fallback_recipes: list[GenreRecipe] = field(default_factory=load_seed_recipes)
    analyze_fn: Callable[[Path], DSPAnalysisReport] = analyze_track
    master_fn: Callable[..., ClubMasterResult] = master_for_club
    dj_server: DJMetadataBridgeMCPServer = field(default_factory=DJMetadataBridgeMCPServer)


def _select_recipe(
    manifest: TrackManifest,
    analysis: DSPAnalysisReport,
    deps: SwarmDependencies,
) -> GenreRecipe:
    """Retrieve closest matching `GenreRecipe` from Hive Mind or fallback seed recipes."""
    if deps.hive_mind_store is not None:
        query_embedding = [
            analysis.bpm / 140.0,
            analysis.swing_ratio_pct / 75.0,
            abs(analysis.integrated_lufs) / 20.0,
        ]
        try:
            matches = deps.hive_mind_store.search_similar_recipes(
                query_embedding,
                genre=manifest.target_genre,
                limit=1,
            )
            if matches:
                return matches[0][0]
        except Exception:
            pass

    for recipe in deps.fallback_recipes:
        if recipe.genre == manifest.target_genre:
            return recipe
    if deps.fallback_recipes:
        return deps.fallback_recipes[0]
    raise RuntimeError(f"No GenreRecipe found for target_genre '{manifest.target_genre}'")


def build_swarm_graph(
    deps: SwarmDependencies,
    *,
    checkpointer: Any = None,
) -> Any:
    """Compile the LangGraph 5-Agent Swarm with optional Postgres or in-memory checkpointing."""
    resolved_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    def ingest_and_dsp_analyst(state: SwarmState) -> SwarmState:
        """Agent 1: Validate manifest, run DSP analysis, and retrieve closest GenreRecipe."""
        manifest = TrackManifest.model_validate(state["manifest"])
        ticket = state["ticket"].model_copy(update={"status": "analyzing"})
        source_path = Path(state["source_audio_path"])
        dsp_report = deps.analyze_fn(source_path)
        recipe = _select_recipe(manifest, dsp_report, deps)

        return {
            "manifest": manifest,
            "ticket": ticket,
            "dsp_report": dsp_report,
            "selected_recipe": recipe,
            "stage": "drop_preview_16bar",
            "retry_count": 0,
            "max_retries": deps.critic.policy.max_retries,
        }

    def producer_prompt_architect(state: SwarmState) -> SwarmState:
        """Agent 2: Compile stage-aware SynthesisRequest and conditioning with retry feedback."""
        recipe = state["selected_recipe"]
        analysis = state["dsp_report"]
        stage = state.get("stage", "drop_preview_16bar")
        engine: SynthesisEngine = state.get("engine", "ace_step_15_xl_sft")
        prior_verdict = state.get("verdict")
        # Only pass prior verdict as retry feedback if the previous verdict was rejected
        retry_verdict = (
            prior_verdict if prior_verdict is not None and not prior_verdict.accepted else None
        )

        conditioning = deps.synth_server.compile_conditioning(
            recipe,
            analysis,
            stage=stage,
            engine=engine,
            prior_verdict=retry_verdict,
        )
        ticket = state["ticket"].model_copy(update={"status": "synthesizing"})
        return {
            "conditioning": conditioning,
            "ticket": ticket,
        }

    def neural_synth_runner(state: SwarmState) -> SwarmState:
        """Agent 3: Dispatch synthesis through `mcp_neural_synth`."""
        conditioning = state["conditioning"]
        work_dir = Path(state["work_dir"])
        stage = state.get("stage", "drop_preview_16bar")
        retry_count = state.get("retry_count", 0)
        out_path = work_dir / f"synth_{stage}_attempt{retry_count}.wav"

        result = deps.synth_server.run_synthesis(
            conditioning,
            source_audio_path=Path(state["source_audio_path"]),
            output_path=out_path,
        )
        return {"synth_output_path": str(result.output_path)}

    def three_gate_critic(state: SwarmState) -> SwarmState:
        """Agent 4: Run 3-Gate Critic, log reward to Hive Mind, and determine stage routing."""
        candidate_path = Path(state["synth_output_path"])
        candidate_analysis = deps.analyze_fn(candidate_path)
        conditioning = state["conditioning"]
        manifest = state["manifest"]
        recipe = state["selected_recipe"]
        ticket = state["ticket"].model_copy(update={"status": "critiquing"})

        verdict = deps.critic.evaluate(
            candidate_path,
            candidate_analysis,
            manifest,
            target_bpm=conditioning.bpm,
            text_prompt=conditioning.text_prompt,
            anchor_audio_path=Path(state["source_audio_path"]),
        )

        if deps.hive_mind_store is not None:
            deps.hive_mind_store.log_critic_reward(
                ticket.job_id,
                verdict,
                recipe_id=recipe.recipe_id,
            )

        stage = state.get("stage", "drop_preview_16bar")
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", deps.critic.policy.max_retries)

        next_stage: SynthesisStage = stage
        next_retry_count = retry_count
        decision: Literal["retry_or_promote", "finalize"]

        if verdict.accepted:
            if stage == "drop_preview_16bar":
                next_stage = "full_render"
                decision = "retry_or_promote"
            else:
                decision = "finalize"
        elif retry_count < max_retries:
            next_retry_count = retry_count + 1
            decision = "retry_or_promote"
        else:
            decision = "finalize"

        updated_ticket = ticket.model_copy(update={"retry_count": next_retry_count})
        return {
            "candidate_dsp_report": candidate_analysis,
            "verdict": verdict,
            "stage": next_stage,
            "retry_count": next_retry_count,
            "ticket": updated_ticket,
            "route_decision": decision,
        }

    def route_after_critic(state: SwarmState) -> Literal["retry_or_promote", "finalize"]:
        return state.get("route_decision", "finalize")

    def club_master_and_dj_tagger(state: SwarmState) -> SwarmState:
        """Agent 5: Master accepted renders, write Serato DJ tags, and finalize JobTicket."""
        verdict = state["verdict"]
        ticket = state["ticket"]
        manifest = state["manifest"]
        recipe = state["selected_recipe"]

        if not verdict.accepted:
            failed_ticket = ticket.model_copy(
                update={"status": "failed", "retry_count": state.get("retry_count", 0)}
            )
            return {"ticket": failed_ticket}

        work_dir = Path(state["work_dir"])
        synth_path = Path(state["synth_output_path"])
        master_path = work_dir / f"{manifest.track_id}_club_master.wav"

        master_result = deps.master_fn(
            synth_path,
            master_path,
            target_lufs=recipe.target_lufs,
        )

        version_hash = f"v{manifest.output_version}-{manifest.source_sha256[:12]}"
        metadata_plan = deps.dj_server.build_metadata_plan_from_analysis(
            master_result.dsp_report,
            version_hash=version_hash,
            export_formats=["wav"],
        )

        tagged_path = work_dir / f"{manifest.track_id}_dj_ready.wav"
        deps.dj_server.sanitize_and_tag_audio(
            master_result.output_path,
            metadata_plan,
            report=master_result.dsp_report,
            output_path=tagged_path,
        )

        completed_ticket = ticket.model_copy(
            update={
                "status": "completed",
                "output_artifacts": {
                    "master_wav": str(master_result.output_path),
                    "dj_tagged_wav": str(tagged_path),
                    "version_hash": version_hash,
                },
            }
        )
        return {
            "master_output_path": str(master_result.output_path),
            "metadata_plan": metadata_plan,
            "ticket": completed_ticket,
        }

    graph: StateGraph[SwarmState] = StateGraph(SwarmState)
    graph.add_node("ingest_and_dsp_analyst", ingest_and_dsp_analyst)
    graph.add_node("producer_prompt_architect", producer_prompt_architect)
    graph.add_node("neural_synth_runner", neural_synth_runner)
    graph.add_node("three_gate_critic", three_gate_critic)
    graph.add_node("club_master_and_dj_tagger", club_master_and_dj_tagger)

    graph.add_edge(START, "ingest_and_dsp_analyst")
    graph.add_edge("ingest_and_dsp_analyst", "producer_prompt_architect")
    graph.add_edge("producer_prompt_architect", "neural_synth_runner")
    graph.add_edge("neural_synth_runner", "three_gate_critic")
    graph.add_conditional_edges(
        "three_gate_critic",
        route_after_critic,
        {
            "retry_or_promote": "producer_prompt_architect",
            "finalize": "club_master_and_dj_tagger",
        },
    )
    graph.add_edge("club_master_and_dj_tagger", END)

    return graph.compile(checkpointer=resolved_checkpointer)


def run_swarm_pipeline(
    *,
    manifest: TrackManifest,
    ticket: JobTicket,
    source_audio_path: Path,
    work_dir: Path,
    deps: SwarmDependencies,
    engine: SynthesisEngine = "ace_step_15_xl_sft",
    checkpointer: Any = None,
) -> SwarmState:
    """Execute the full 5-Agent LangGraph swarm for a single track job."""
    work_dir.mkdir(parents=True, exist_ok=True)
    compiled = build_swarm_graph(deps, checkpointer=checkpointer)
    initial_state: SwarmState = {
        "manifest": manifest,
        "ticket": ticket,
        "source_audio_path": str(source_audio_path),
        "work_dir": str(work_dir),
        "engine": engine,
    }
    config = {"configurable": {"thread_id": str(ticket.job_id)}}
    final_state: SwarmState = compiled.invoke(initial_state, config=config)
    return final_state
