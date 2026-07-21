# RI-AI Development Contract

This document defines the rules that every AI coding assistant must follow.

These rules have higher priority than convenience.

---

## General Rules

Do NOT redesign the project architecture.

Do NOT create unnecessary folders.

Do NOT create unnecessary files.

Do NOT introduce libraries without reason.

Do NOT implement features outside the requested sprint.

If information is missing, ask instead of assuming.

---

## Code Philosophy

Write code that is:

Simple

Readable

Maintainable

Reusable

Production Quality

Avoid shortcuts.

Avoid hacks.

Avoid duplicated logic.

---

## Modularity

Each file should have one responsibility.

Each class should have one responsibility.

Each function should perform one task.

Avoid large files.

---

## Naming

Use descriptive names.

Bad

process()

Good

extract_chapter_content()

Bad

x

Good

chapter_title

---

## Comments

Only comment complex logic.

Do NOT comment obvious code.

---

## Error Handling

Always handle exceptions gracefully.

Provide meaningful error messages.

Never silently ignore exceptions.

---

## Logging

Print statements should not be used in production code.

Prefer structured logging when needed.

---

## Scope Control

Never implement future features.

Implement only what is requested.

---

## Out of Scope

Authentication

Docker

Frontend

FastAPI

Embeddings

LLM

Vector Database

Unless explicitly requested.

---

## AI Rule

If the requested task can be solved by modifying existing code,

modify existing code instead of generating new implementations.

Always preserve project consistency.