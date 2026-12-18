"""Hình dạng dữ liệu vào/ra của API. FastAPI dùng chúng để tự kiểm tra input và sinh tài liệu /docs."""
from pydantic import BaseModel, Field, model_validator

MAX_POINTS = 20_000


class StrokesRequest(BaseModel):
    # strokes = danh sách nét; mỗi nét = danh sách điểm [x, y]. Toạ độ pixel bất kỳ, gốc ở góc trên trái.
    strokes: list[list[tuple[float, float]]] = Field(max_length=200, examples=[[[[10, 10], [60, 80], [110, 10]]]])

    @model_validator(mode="after")
    def _limit_points(self):
        if sum(len(s) for s in self.strokes) > MAX_POINTS:
            raise ValueError(f"Tối đa {MAX_POINTS} điểm")
        return self


class Guess(BaseModel):
    label: str
    prob: float


class Prediction(BaseModel):
    prediction: str          # lớp có xác suất cao nhất
    confidence: float        # xác suất của lớp đó (không phải accuracy của model!)
    top_3: list[Guess]
    model_version: str
    processing_ms: float
