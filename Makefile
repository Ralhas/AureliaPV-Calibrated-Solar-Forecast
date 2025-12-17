.PHONY: setup lint test

setup:
\tpre-commit install

lint:
\tpre-commit run --all-files

test:
\tpytest -q