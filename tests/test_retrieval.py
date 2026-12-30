from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.arxiv_tool import search_arxiv


def test_arxiv_search_serializes_paper_metadata_without_network_access():
    paper = SimpleNamespace(
        title="Reliable Evidence Retrieval",
        summary="A short abstract.\nWith a second line.",
        authors=[SimpleNamespace(name="Example Author")],
        published=datetime(2025, 1, 2),
        pdf_url="https://arxiv.org/pdf/2501.12345",
        entry_id="https://arxiv.org/abs/2501.12345",
    )
    client = Mock()
    client.results.return_value = [paper]

    with patch("tools.arxiv_tool.arxiv.Client", return_value=client), patch(
        "tools.arxiv_tool.arxiv.Search",
        return_value=object(),
    ) as search:
        results = search_arxiv.invoke({"query": "evidence retrieval", "max_results": 2})

    assert results == [
        {
            "title": "Reliable Evidence Retrieval",
            "abstract": "A short abstract. With a second line.",
            "authors": ["Example Author"],
            "year": 2025,
            "url": "https://arxiv.org/pdf/2501.12345",
            "source": "ArXiv",
            "citation_count": 0,
        }
    ]
    assert search.call_args.kwargs["max_results"] == 2
