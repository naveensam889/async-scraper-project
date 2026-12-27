from pydantic import BaseModel, Field, HttpUrl


class ValidLink(BaseModel):
    links: list[HttpUrl] = Field(..., description="List of target URLs to process")


class Structure(BaseModel):
    text: str = Field(
        ..., min_length=1, description="Extracted clean text from the source"
    )
    title: str = Field(default="Untitled", description="Title of the source")
    source: HttpUrl = Field(..., description="The canonical URL of the text")
    date: str | None = Field(default=None, description="Date article was posted")
    hostname: str | None = Field(
        default=None, description="The base domain of a website"
    )


class ChunkItem(BaseModel):
    title: str | None = Field(default="Untitled", description="Title of the source")
    text: str = Field(
        ..., min_length=1, description="Extracted clean text from the source"
    )
    source: HttpUrl = Field(..., description="The canonical URL of the text")
    hostname: str | None = Field(
        default=None, description="The base domain of a website"
    )
    date: str | None = Field(default=None, description="Date article was posted")
    chunk_index: int = Field(..., description="Index of the chunk")
    token_count: int = Field(..., description="Token count of the index")
