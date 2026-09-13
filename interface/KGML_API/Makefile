.PHONY: serve dev docker up down
serve:            ## lancer en local (venv requis)
	uvicorn app.main:app --host 0.0.0.0 --port 8000
dev:              ## lancer avec rechargement auto
	uvicorn app.main:app --reload --port 8000
docker:           ## construire l'image
	docker build -t kgml-api .
up:               ## lancer via docker compose
	docker compose up --build
down:
	docker compose down
