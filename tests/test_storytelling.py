import pytest
from src.utils.storytelling import (
    generate_market_story,
    generate_growth_story
)

def test_generate_market_story(mock_df, mock_kpis):
    story = generate_market_story(mock_df, mock_kpis)
    assert isinstance(story, str)
    assert len(story) > 10

def test_generate_growth_story(mock_df, mock_kpis):
    story = generate_growth_story(mock_df, mock_kpis)
    assert isinstance(story, str)
    assert len(story) > 10
