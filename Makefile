.PHONY: build build-whisper whisper-lib ai-libs test test-race test-cover lint vet fmt clean login serve bridge smoke e2e upgrade-check

# fmt uses process substitution; force bash so `make lint` works under a POSIX /bin/sh
SHELL := /bin/bash

BIN := ./bin/whatsapp-mcp
PKGS := ./...
GO := go
VERSION := $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
LDFLAGS := -X main.Version=$(VERSION)
# sqlite_fts5 enables the full-text index behind search_messages; without it
# search falls back to substring matching.
TAGS := sqlite_fts5

build:
	mkdir -p bin
	$(GO) build -tags "$(TAGS)" -ldflags "$(LDFLAGS)" -o $(BIN) ./cmd/whatsapp-mcp

# Local AI: whisper.cpp (speech-to-text), llama.cpp (embeddings for semantic
# search) and libopus linked into the binary, Vulkan GPU with CPU fallback.
# Needs cmake, glslc, libvulkan-dev, spirv-headers and libopus-dev.
WHISPER_DIR := third_party/whisper.cpp
WHISPER_TAG ?= v1.9.6
LLAMA_TAG ?= b13209
AI_PREFIX := third_party/ai

whisper-lib:
	@test -f $(AI_PREFIX)/lib/libwhisper.a -a -f $(AI_PREFIX)/lib/libllama.a || $(MAKE) ai-libs

# Builds llama.cpp (embeddings) and whisper.cpp (speech) on ONE shared ggml
# with Vulkan, installed under $(AI_PREFIX) (third_party/ai). Two copies of
# ggml in one binary would clash at link time.
ai-libs:
	@test -d third_party/llama.cpp || git clone --depth 1 --branch $(LLAMA_TAG) https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
	@test -d $(WHISPER_DIR) || git clone --depth 1 --branch $(WHISPER_TAG) https://github.com/ggml-org/whisper.cpp.git $(WHISPER_DIR)
	cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
		-DCMAKE_INSTALL_PREFIX=$(abspath $(AI_PREFIX)) -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON \
		-DGGML_F16C=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
		-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
	cmake --build third_party/llama.cpp/build -j && cmake --install third_party/llama.cpp/build
	cmake -S $(WHISPER_DIR) -B $(WHISPER_DIR)/build-sys -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
		-DCMAKE_INSTALL_PREFIX=$(abspath $(AI_PREFIX)) -DCMAKE_PREFIX_PATH=$(abspath $(AI_PREFIX)) -DWHISPER_USE_SYSTEM_GGML=ON \
		-DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_SERVER=OFF
	cmake --build $(WHISPER_DIR)/build-sys -j && cmake --install $(WHISPER_DIR)/build-sys

build-whisper: whisper-lib
	mkdir -p bin
	$(GO) build -tags "$(TAGS) whisper" -ldflags "$(LDFLAGS)" -o $(BIN) ./cmd/whatsapp-mcp

test:
	$(GO) test -tags "$(TAGS)" $(PKGS)

test-race:
	$(GO) test -tags "$(TAGS)" -race $(PKGS)

test-cover:
	$(GO) test -tags "$(TAGS)" -race -coverprofile=cover.out $(PKGS)
	$(GO) tool cover -func=cover.out | tail -1

vet:
	$(GO) vet -tags "$(TAGS)" $(PKGS)

fmt:
	@diff -u <(echo -n) <(gofmt -d .) || (echo "gofmt differences found"; exit 1)

lint: vet fmt

e2e: build
	$(GO) test -tags "$(TAGS) e2e" ./e2e/...

login: build
	$(BIN) login

serve: build
	$(BIN) serve

bridge: build
	$(BIN) bridge

smoke: build
	@set -eu; store=$$(mktemp -d "$${TMPDIR:-/tmp}/whatsapp-mcp-smoke.XXXXXX"); \
	trap 'rm -rf -- "$$store"' EXIT; \
	$(BIN) -store "$$store" smoke

clean:
	rm -rf bin cover.out

upgrade-check:
	$(GO) get go.mau.fi/whatsmeow@main
	$(GO) mod tidy
	$(GO) build ./...
	$(GO) test -tags "$(TAGS)" $(PKGS)
