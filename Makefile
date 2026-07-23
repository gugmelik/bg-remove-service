.PHONY: install install-rembg install-birefnet dev run test docker

install:            ## Core deps (stub backend runs with just these)
	pip install -r requirements-dev.txt

install-rembg:      ## Enable the CPU rembg backend
	pip install -r requirements-rembg.txt

install-birefnet:   ## Enable the production BiRefNet backend
	pip install -r requirements-birefnet.txt

run:                ## Run the server (uses BGR_BACKEND from env/.env)
	uvicorn app.main:app --host 0.0.0.0 --port 8000

dev:                ## Run with autoreload
	uvicorn app.main:app --reload --port 8000

test:               ## Run the test suite (stub backend, no model downloads)
	BGR_BACKEND=stub pytest -q

docker:             ## Build the container image
	docker build -t bg-remove-service .
