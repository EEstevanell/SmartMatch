"""Command line interface for TM retrieval experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import typer
import weaviate

from tm_retrieval.config import ConfigError, ExperimentConfig, load_config
from tm_retrieval.dataset import TranslationUnit, load_units
from tm_retrieval.experiments import ExperimentRunner, load_experiment_suite
from tm_retrieval.experiments.config import DEFAULT_WEAVIATE_URL, TelemetryRuntimeOptions
from tm_retrieval.retrievers.base import RetrievedUnit, Retriever
from tm_retrieval.retrievers.hybrid import HybridRetriever
from tm_retrieval.retrievers.levenshtein import LevenshteinRetriever
from tm_retrieval.retrievers.pensieve import PensieveRetriever, PensieveUnavailableError
from tm_retrieval.retrievers.semantic import SemanticRetriever

app = typer.Typer(help="Translation Memory retrieval experimentation toolkit.")
experiments_app = typer.Typer(help="Define and execute experiment suites.")
weaviate_app = typer.Typer(help="Inspect and manage Weaviate schemas and data.")
schema_app = typer.Typer(help="Schema CRUD helpers.")
data_app = typer.Typer(help="Inspect and mutate data objects.")
weaviate_app.add_typer(schema_app, name="schema")
weaviate_app.add_typer(data_app, name="data")
app.add_typer(experiments_app, name="experiments")
app.add_typer(weaviate_app, name="weaviate")


def _clean_option(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = value.strip()
    return text or None


def _load_dataset(config: ExperimentConfig) -> list[TranslationUnit]:
    return load_units(
        path=config.dataset.path,
        source_field=config.dataset.source_field,
        target_field=config.dataset.target_field,
        metadata_fields=config.dataset.metadata_fields,
    )


def _build_retrievers(config: ExperimentConfig, units: list[TranslationUnit]) -> Dict[str, Retriever]:
    retrievers: Dict[str, Retriever] = {}

    levenshtein = LevenshteinRetriever(processor=config.levenshtein.processor)
    levenshtein.index(units)
    retrievers[levenshtein.name] = levenshtein

    try:
        semantic = SemanticRetriever(
            model_name=config.semantic.model.model_name,
            weaviate_url=config.semantic.vector_db.url,
            index_name=config.semantic.vector_db.index_name,
            batch_size=config.semantic.model.batch_size,
            device=config.semantic.model.device,
            provider=config.semantic.model.provider,
            api_key_env=config.semantic.model.api_key_env,
            api_base=config.semantic.model.api_base,
            metadata_fields=config.dataset.metadata_fields,
        )
        semantic.index(units)
        retrievers[semantic.name] = semantic
    except Exception as err:  # pragma: no cover - runtime failure guard
        typer.secho(f"Semantic retriever unavailable: {err}", fg=typer.colors.YELLOW)

    if config.pensieve:
        try:
            pensieve = PensieveRetriever(
                tm_directory=config.pensieve.tm_directory,
                source_language=config.pensieve.source_language,
                target_language=config.pensieve.target_language,
                threshold=config.pensieve.threshold,
                max_hits=config.pensieve.max_hits,
                okapi_home=config.pensieve.okapi_home,
                use_server=config.pensieve.use_server,
                server_url=config.pensieve.server_url,
            )
            pensieve.index([])
            retrievers[pensieve.name] = pensieve
        except PensieveUnavailableError as err:
            typer.secho(f"Pensieve retriever unavailable: {err}", fg=typer.colors.YELLOW)
        except Exception as err:  # pragma: no cover - dependency guard
            typer.secho(f"Pensieve retriever failed to initialize: {err}", fg=typer.colors.YELLOW)

    hybrid = HybridRetriever(
        retriever_map=dict(retrievers),
        sequence=config.hybrid.sequence,
    )
    retrievers[hybrid.name] = hybrid
    return retrievers


def _display_results(results: list[RetrievedUnit]) -> None:
    if not results:
        typer.echo("No matches found.")
        return
    for idx, item in enumerate(results, start=1):
        typer.echo(
            f"[{idx}] ({item.method}) score={item.score:.3f}\n"
            f"    source: {item.unit.source}\n"
            f"    target: {item.unit.target}"
        )
        if item.unit.metadata:
            typer.echo(f"    metadata: {item.unit.metadata}")


def _weaviate_client_or_exit(url: str) -> weaviate.Client:
    try:
        return weaviate.Client(url=url)
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Unable to connect to Weaviate at {url}: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


def _parse_property_specs(specs: Iterable[str]) -> List[dict[str, object]]:
    properties: List[dict[str, object]] = []
    for spec in specs:
        if ":" not in spec:
            raise typer.BadParameter(f"Invalid property spec '{spec}'. Expected 'name:type'.")
        name, data_type = spec.split(":", 1)
        name = name.strip()
        data_type = data_type.strip()
        if not name or not data_type:
            raise typer.BadParameter(f"Invalid property spec '{spec}'. Expected 'name:type'.")
        properties.append({"name": name, "dataType": [data_type]})
    return properties


def _parse_kv_pairs(pairs: Iterable[str]) -> dict[str, str]:
    payload: dict[str, str] = {}
    for raw in pairs:
        if "=" not in raw:
            raise typer.BadParameter(f"Invalid key/value '{raw}'. Expected 'key=value'.")
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise typer.BadParameter(f"Empty key provided in '{raw}'.")
        payload[key] = value
    return payload


@app.command()
def search(
    config_path: Path = typer.Argument(..., help="Path to the experiment YAML configuration."),
    query: str = typer.Argument(..., help="Source sentence to search in the translation memory."),
    method: str = typer.Option("hybrid", "-m", "--method", help="Retrieval method to use."),
    top_k: int = typer.Option(5, "-k", "--top-k", min=1, help="Number of results to return."),
) -> None:
    """Execute a retrieval query using the selected method."""
    try:
        config = load_config(config_path)
    except ConfigError as err:
        raise typer.BadParameter(str(err))

    units = _load_dataset(config)
    retrievers = _build_retrievers(config, units)

    if method not in retrievers:
        available = ", ".join(sorted(retrievers))
        raise typer.BadParameter(f"Unknown retriever '{method}'. Available: {available}")

    results = retrievers[method].retrieve(query, top_k)
    _display_results(results)


@schema_app.command("list")
def list_schemas(
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL, "--url", help="Weaviate endpoint URL (default: local compose stack)."
    ),
) -> None:
    """Print all schema classes currently registered in Weaviate."""
    client = _weaviate_client_or_exit(url)
    schema = client.schema.get()
    typer.echo(json.dumps(schema.get("classes", schema), indent=2))


@schema_app.command("create")
def create_schema(
    class_name: str = typer.Argument(..., help="Name of the Weaviate class to create."),
    properties: List[str] = typer.Option(
        [],
        "--property",
        "-p",
        help="Property definition in 'name:type' form. Repeat for multiple fields.",
    ),
    vectorizer: str = typer.Option(
        "none",
        "--vectorizer",
        help="Weaviate vectorizer to use for the class (default: none).",
    ),
    description: Optional[str] = typer.Option(None, "--description", help="Optional class description."),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
) -> None:
    """Create a Weaviate class with the provided properties."""
    client = _weaviate_client_or_exit(url)
    props = _parse_property_specs(properties)
    class_obj = {
        "class": class_name,
        "vectorizer": vectorizer,
        "properties": props,
    }
    if description:
        class_obj["description"] = description
    try:
        client.schema.create_class(class_obj)
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to create schema '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"Created class '{class_name}' with {len(props)} properties.", fg=typer.colors.GREEN)


@schema_app.command("delete")
def delete_schema(
    class_name: str = typer.Argument(..., help="Name of the class to delete."),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
    force: bool = typer.Option(False, "--force", help="Skip confirmation prompt."),
) -> None:
    """Delete a Weaviate class."""
    if not force:
        confirmed = typer.confirm(
            f"Delete class '{class_name}' from Weaviate? This action cannot be undone.",
            default=False,
        )
        if not confirmed:
            typer.echo("Aborted.")
            raise typer.Exit()
    client = _weaviate_client_or_exit(url)
    try:
        client.schema.delete_class(class_name)
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to delete class '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"Deleted class '{class_name}'.", fg=typer.colors.GREEN)


@schema_app.command("delete-all")
def delete_all_schemas(
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
    force: bool = typer.Option(False, "--force", help="Skip confirmation prompt."),
) -> None:
    """Delete all classes and data from the connected Weaviate instance."""
    if not force:
        confirmed = typer.confirm(
            "Delete the entire Weaviate schema (all classes and objects)?",
            default=False,
        )
        if not confirmed:
            typer.echo("Aborted.")
            raise typer.Exit()
    client = _weaviate_client_or_exit(url)
    try:
        client.schema.delete_all()
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to delete full schema: {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho("Deleted all classes and data from Weaviate.", fg=typer.colors.GREEN)


@data_app.command("list")
def list_data(
    class_name: str = typer.Argument(..., help="Name of the class to inspect."),
    limit: int = typer.Option(10, "--limit", "-l", min=1, help="Maximum number of objects to fetch."),
    properties: List[str] = typer.Option(
        [],
        "--property",
        "-p",
        help="Properties to include in the result. Defaults to all.",
    ),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
) -> None:
    """List data objects stored in a Weaviate class."""
    client = _weaviate_client_or_exit(url)
    try:
        response = client.data_object.get(
            class_name=class_name,
            limit=limit,
        )
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to fetch data for '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    objects = response.get("objects", []) if isinstance(response, dict) else response
    if properties:
        projected = []
        for obj in objects:
            props = obj.get("properties", {})
            obj = dict(obj)
            obj["properties"] = {key: props.get(key) for key in properties}
            projected.append(obj)
        objects = projected
    typer.echo(json.dumps(objects, indent=2))


@data_app.command("create")
def create_data_object(
    class_name: str = typer.Argument(..., help="Class where the object will be stored."),
    properties: List[str] = typer.Option(
        [],
        "--property",
        "-p",
        help="Property assignment in 'key=value' form. Repeat for multiple entries.",
    ),
    uuid: Optional[str] = typer.Option(None, "--uuid", help="Optional UUID to assign."),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
) -> None:
    """Create a data object inside a Weaviate class."""
    client = _weaviate_client_or_exit(url)
    payload = _parse_kv_pairs(properties)
    try:
        object_uuid = client.data_object.create(
            data_object=payload,
            class_name=class_name,
            uuid=uuid,
        )
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to create object in '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"Created object in '{class_name}' with id={object_uuid}.", fg=typer.colors.GREEN)


@data_app.command("update")
def update_data_object(
    class_name: str = typer.Argument(..., help="Class containing the object."),
    uuid: str = typer.Argument(..., help="UUID of the object to update."),
    properties: List[str] = typer.Option(
        [],
        "--property",
        "-p",
        help="Property assignment in 'key=value' form. Repeat for multiple entries.",
    ),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
) -> None:
    """Update properties of an existing Weaviate object."""
    client = _weaviate_client_or_exit(url)
    payload = _parse_kv_pairs(properties)
    try:
        client.data_object.update(
            uuid=uuid,
            class_name=class_name,
            data_object=payload,
        )
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to update object '{uuid}' in '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"Updated object '{uuid}' in '{class_name}'.", fg=typer.colors.GREEN)


@data_app.command("delete")
def delete_data_object(
    class_name: str = typer.Argument(..., help="Class containing the object."),
    uuid: str = typer.Argument(..., help="UUID of the object to delete."),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
    force: bool = typer.Option(False, "--force", help="Skip confirmation prompt."),
) -> None:
    """Delete a data object from Weaviate."""
    if not force:
        confirmed = typer.confirm(
            f"Delete object '{uuid}' from class '{class_name}'? This action cannot be undone.",
            default=False,
        )
        if not confirmed:
            typer.echo("Aborted.")
            raise typer.Exit()
    client = _weaviate_client_or_exit(url)
    try:
        client.data_object.delete(uuid=uuid, class_name=class_name)
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to delete object '{uuid}' in '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"Deleted object '{uuid}' from '{class_name}'.", fg=typer.colors.GREEN)


@data_app.command("purge")
def purge_data(
    class_name: str = typer.Argument(..., help="Class to purge."),
    url: str = typer.Option(
        DEFAULT_WEAVIATE_URL,
        "--url",
        help="Weaviate endpoint URL (default: local compose stack).",
    ),
    force: bool = typer.Option(False, "--force", help="Skip confirmation prompt."),
) -> None:
    """Delete every object in a Weaviate class."""
    if not force:
        confirmed = typer.confirm(
            f"Delete all objects from class '{class_name}'?",
            default=False,
        )
        if not confirmed:
            typer.echo("Aborted.")
            raise typer.Exit()
    client = _weaviate_client_or_exit(url)
    try:
        result = client.batch.delete_objects(
            class_name=class_name,
            where=None,
            output="minimal",
        )
    except Exception as exc:  # pragma: no cover - network guard
        typer.secho(f"Failed to purge class '{class_name}': {exc}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(result or {}, indent=2))
    typer.secho(f"Deleted all objects from '{class_name}'.", fg=typer.colors.GREEN)


@experiments_app.command("run")
def run_experiments(
    config_path: Path = typer.Argument(..., help="Path to the experiment suite YAML file."),
    overwrite: bool = typer.Option(
        True,
        "--overwrite/--no-overwrite",
        help="Overwrite existing predictions if present (default: overwrite).",
    ),
    telemetry: Optional[bool] = typer.Option(
        None,
        "--telemetry/--no-telemetry",
        help="Override telemetry enablement for this invocation.",
    ),
    telemetry_interval: Optional[float] = typer.Option(
        None,
        "--telemetry-interval",
        help="Sampling interval in seconds for telemetry collectors.",
    ),
    telemetry_country: Optional[str] = typer.Option(
        None,
        "--telemetry-country",
        help="Override CodeCarbon country ISO code (e.g., ES, US).",
    ),
    telemetry_region: Optional[str] = typer.Option(
        None,
        "--telemetry-region",
        help="Override CodeCarbon region label (e.g., valencia, us-west).",
    ),
    telemetry_cloud_provider: Optional[str] = typer.Option(
        None,
        "--telemetry-cloud-provider",
        help="Override CodeCarbon cloud provider metadata (aws, gcp, azure).",
    ),
    telemetry_cloud_region: Optional[str] = typer.Option(
        None,
        "--telemetry-cloud-region",
        help="Override CodeCarbon cloud region metadata (e.g., us-west-2).",
    ),
    telemetry_pue: Optional[float] = typer.Option(
        None,
        "--telemetry-pue",
        help="Override Power Usage Effectiveness (PUE) factor for telemetry calculations.",
    ),
) -> None:
    """Execute the configured experiment suite."""
    try:
        suite = load_experiment_suite(config_path)
    except ConfigError as err:
        raise typer.BadParameter(str(err))

    if telemetry_interval is not None and telemetry_interval <= 0:
        raise typer.BadParameter("Telemetry interval must be greater than 0 seconds.")
    if telemetry_pue is not None and telemetry_pue <= 0:
        raise typer.BadParameter("Telemetry PUE must be greater than 0.")

    runtime_options = TelemetryRuntimeOptions(
        enabled=telemetry,
        sampling_interval_seconds=telemetry_interval,
        country_code=_clean_option(telemetry_country.upper() if telemetry_country else None),
        region=_clean_option(telemetry_region),
        cloud_provider=_clean_option(telemetry_cloud_provider),
        cloud_region=_clean_option(telemetry_cloud_region),
        power_usage_effectiveness=telemetry_pue,
    )
    if not runtime_options.has_overrides():
        runtime_options = None

    runner = ExperimentRunner()
    try:
        results = runner.run_suite(suite, overwrite=overwrite, telemetry_options=runtime_options)
    except ConfigError as err:
        raise typer.BadParameter(str(err))

    for result in results:
        seed_repr = result.run.seed if result.run.seed is not None else "none"
        typer.echo(
            f"{result.run.experiment.name} (seed={seed_repr}) -> {result.predictions_path} "
            f"(metadata: {result.metadata_path})"
        )


def run() -> None:
    app()


if __name__ == "__main__":
    run()
