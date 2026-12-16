.PHONY: dataloader test lint format clean

dataloader:
	sh scripts/compile_dataloader.sh

test:
	PYTHONPATH=. pytest

lint:
	ruff check .

format:
	ruff format .
	clang-format -i dataloader/cpp/*.h dataloader/cpp/*.cpp dataloader/cpp/lib/*.h

clean:
	rm -rf dataloader/cpp/build dataloader/libnn3u_dataloader.so dataloader/libnn3u_dataloader.dylib dataloader/nn3u_dataloader.dll .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
