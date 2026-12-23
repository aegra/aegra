"""Store-related Pydantic models for Agent Protocol"""

from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field, field_validator

from aegra_api.config import MAX_STORE_TTL_MINUTES, require_whole_minutes
from aegra_api.models.search_limit import (
    resolve_search_limit,
    search_limit_json_schema_extra,
)


def _validate_namespace_label(label: str) -> str:
    if not label or "." in label:
        raise ValueError(f"Namespace label {label!r} must be non-empty and cannot contain periods")
    return label


NamespaceLabel = Annotated[str, AfterValidator(_validate_namespace_label)]


class StorePutRequest(BaseModel):
    """Request model for storing items"""

    namespace: list[NamespaceLabel] = Field(..., description="Storage namespace")
    key: str = Field(..., description="Item key")
    value: dict[str, Any] = Field(..., description="Item value (must be a JSON object)")
    ttl: float | None = Field(
        None,
        gt=0,
        le=MAX_STORE_TTL_MINUTES,
        description=(
            "Time to live in minutes. Omitted or null uses `store.ttl.default_ttl`, "
            "and the item never expires when that is unset too. Requires `store.ttl` in aegra.json."
        ),
        json_schema_extra={"multipleOf": 1},
    )

    @field_validator("ttl")
    @classmethod
    def validate_ttl_is_whole_minutes(cls, v: float | None) -> float | None:
        """Fractional minutes would be rounded down to 0 by the store when a read refreshes the item."""
        return require_whole_minutes(v)

    @field_validator("value", mode="before")
    @classmethod
    def validate_value_is_dict(cls, v: Any) -> dict[str, Any]:
        """Validate that value is a dictionary.

        LangGraph store requires values to be dictionaries for proper
        serialization and search functionality.
        """
        if not isinstance(v, dict):
            raise ValueError(f"Value must be a dictionary (JSON object), got {type(v).__name__}")
        return v


class StoreGetResponse(BaseModel):
    """Response model for getting items"""

    key: str = Field(..., description="The item's key within its namespace.")
    value: Any = Field(..., description="The stored value.")
    namespace: list[str] = Field(..., description="The namespace path where this item is stored.")


class StoreSearchRequest(BaseModel):
    """Request model for searching store items"""

    namespace_prefix: list[NamespaceLabel] = Field(..., description="Namespace prefix to search")
    filter: dict[str, Any] | None = Field(None, description="Optional dictionary of key-value pairs to filter results.")
    query: str | None = Field(None, description="Search query")
    # None default + validate_default so omitted and JSON null share one resolver.
    limit: int | None = Field(
        default=None,
        ge=1,
        validate_default=True,
        description="Maximum results",
        json_schema_extra=search_limit_json_schema_extra,
    )
    offset: int | None = Field(0, ge=0, description="Results offset")
    refresh_ttl: bool | None = Field(
        None,
        description=(
            "Whether this search extends the TTL of the items it returns. Omitted or null uses "
            "`store.ttl.refresh_on_read`. Requires `store.ttl` in aegra.json."
        ),
    )

    @field_validator("filter")
    @classmethod
    def validate_filter(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            for condition in value.values():
                if isinstance(condition, dict):
                    for operator in condition:
                        if operator not in {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte"}:
                            raise ValueError(f"Unsupported filter operator: {operator}")
        return value

    @field_validator("limit")
    @classmethod
    def validate_limit(cls: type["StoreSearchRequest"], v: int | None) -> int:
        return resolve_search_limit(v)


class StoreItem(BaseModel):
    """Store item model"""

    key: str = Field(..., description="The item's key within its namespace.")
    value: Any = Field(..., description="The stored value.")
    namespace: list[str] = Field(..., description="The namespace path where this item is stored.")


class StoreSearchResponse(BaseModel):
    """Response model for store search"""

    items: list[StoreItem]
    total: int
    limit: int
    offset: int


class StoreDeleteRequest(BaseModel):
    """Request body for deleting store items (SDK-compatible)."""

    namespace: list[str] = Field(..., description="Namespace path of the item to delete.")
    key: str = Field(..., description="Key of the item to delete.")


class StoreListNamespacesRequest(BaseModel):
    """Request model for listing store namespaces"""

    prefix: list[NamespaceLabel] | None = Field(None, description="Filter by namespace prefix")
    suffix: list[NamespaceLabel] | None = Field(None, description="Filter by namespace suffix")
    max_depth: int | None = Field(None, le=100, ge=1, description="Maximum namespace depth to return")
    limit: int = Field(100, le=1000, ge=1, description="Maximum results")
    offset: int = Field(0, ge=0, description="Results offset")


class StoreListNamespacesResponse(BaseModel):
    """Response model for listing store namespaces"""

    namespaces: list[list[str]]
