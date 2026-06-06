#Requires -Version 5.1
<#
.SYNOPSIS
    Scaffold the GenAI Obsidian vault structure and starter notes.

.DESCRIPTION
    Creates folders, index notes, templates, roadmap notes, and starter concept/tool
    files under your Obsidian GenAI vault. Safe by default: existing files are skipped
    unless -Force is used.

.PARAMETER VaultRoot
    Path to the Obsidian vault root. Default: C:\Users\xuydo\Desktop\My Cloud\Obsidian

.PARAMETER GenAiFolder
    Name of the GenAI folder inside the vault. Default: GenAI

.PARAMETER Force
    Overwrite existing markdown files created by this script.

.EXAMPLE
    .\setup-obsidian-genai.ps1

.EXAMPLE
    .\setup-obsidian-genai.ps1 -VaultRoot "D:\Obsidian" -Force
#>
[CmdletBinding()]
param(
    [string]$VaultRoot = "C:\Users\xuydo\Desktop\My Cloud\Obsidian",
    [string]$GenAiFolder = "GenAI",
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$GenAiRoot = Join-Path $VaultRoot $GenAiFolder
$MainIndex = Join-Path $GenAiRoot "_034 Gen AI.md"
$Today = (Get-Date).ToString("yyyy-MM-dd")

function Write-Step([string]$Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Ensure-Directory([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
        Write-Host "  + dir  $Path"
    }
}

function Write-MarkdownFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Content
    )

    $parent = Split-Path -Parent $Path
    if ($parent) { Ensure-Directory $parent }

    if ((Test-Path -LiteralPath $Path) -and -not $Force) {
        Write-Host "  ~ skip $Path (exists)" -ForegroundColor DarkYellow
        return
    }

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
    Write-Host "  + file $Path" -ForegroundColor Green
}

# ---------------------------------------------------------------------------
# Backup
# ---------------------------------------------------------------------------
Write-Step "Checking vault path"
if (-not (Test-Path -LiteralPath $VaultRoot)) {
    throw "Vault root not found: $VaultRoot`nEdit -VaultRoot or create the folder first."
}

$backupRoot = Join-Path $VaultRoot ("_Backups\GenAI-setup-{0}" -f (Get-Date -Format "yyyy-MM-dd-HHmmss"))
if (Test-Path -LiteralPath $GenAiRoot) {
    Write-Step "Backing up existing GenAI folder"
    Ensure-Directory (Split-Path $backupRoot -Parent)
    Copy-Item -LiteralPath $GenAiRoot -Destination $backupRoot -Recurse -Force
    Write-Host "  backup: $backupRoot"
} else {
    Write-Step "No existing GenAI folder — creating fresh structure"
}

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
Write-Step "Creating folder structure"
$folders = @(
    "_Inbox",
    "_Indexes",
    "01 Foundations",
    "02 Prompt Engineering",
    "03 RAG",
    "04 Agents",
    "05 Structured Outputs",
    "06 Evaluation",
    "07 Fine-Tuning",
    "08 Local Inference",
    "09 APIs and Providers",
    "10 Deployment",
    "11 Multimodal",
    "12 Safety and Guardrails",
    "Projects",
    "Experiments",
    "Tools",
    "Papers",
    "Templates",
    "Archive"
)
foreach ($folder in $folders) {
    Ensure-Directory (Join-Path $GenAiRoot $folder)
}

# ---------------------------------------------------------------------------
# Main index
# ---------------------------------------------------------------------------
Write-Step "Writing main index and sub-indexes"

$mainIndexContent = @"
---
title: Gen AI
aliases:
  - GenAI
  - Generative AI
type: index
status: active
tags:
  - genai
  - genai/index
created: $Today
updated: $Today
---

# Gen AI

Master index for your GenAI learning vault. Start here, then drill into sub-indexes and phase folders.

## Start Here

- [[_Indexes/GenAI Roadmap|Learning Roadmap]]
- [[_Indexes/GenAI Tools|Tools]]
- [[_Indexes/GenAI Concepts|Concepts]]
- [[_Indexes/GenAI Projects|Projects]]
- [[_Indexes/GenAI Papers|Papers]]
- [[_Indexes/GenAI Prompts|Prompts]]
- [[_Inbox/Inbox|Inbox]]

## Learning Phases

1. [[01 Foundations/_MOC Foundations|Foundations]]
2. [[02 Prompt Engineering/_MOC Prompt Engineering|Prompt Engineering]]
3. [[03 RAG/_MOC RAG|RAG]]
4. [[04 Agents/_MOC Agents|Agents]]
5. [[05 Structured Outputs/_MOC Structured Outputs|Structured Outputs]]
6. [[06 Evaluation/_MOC Evaluation|Evaluation]]
7. [[07 Fine-Tuning/_MOC Fine-Tuning|Fine-Tuning]]
8. [[08 Local Inference/_MOC Local Inference|Local Inference]]
9. [[09 APIs and Providers/_MOC APIs and Providers|APIs and Providers]]
10. [[10 Deployment/_MOC Deployment|Deployment]]
11. [[11 Multimodal/_MOC Multimodal|Multimodal]]
12. [[12 Safety and Guardrails/_MOC Safety and Guardrails|Safety and Guardrails]]

## Current Priority Stack

- [ ] [[Tools/Instructor|Instructor]]
- [ ] [[Tools/RAGAS|RAGAS]]
- [ ] [[Tools/Unsloth|Unsloth]]
- [ ] [[Tools/LiteLLM|LiteLLM]]
- [ ] [[Tools/LangGraph|LangGraph]]
- [ ] [[Tools/Qdrant|Qdrant]]
- [ ] [[Tools/LangSmith|LangSmith]]
- [ ] [[Tools/FastAPI|FastAPI]]
- [ ] [[Tools/vLLM|vLLM]]
- [ ] [[Tools/DeepEval|DeepEval]]

## Active Projects

``````dataview
TABLE status, priority, areas, file.mtime AS updated
FROM "GenAI/Projects"
WHERE type = "project" AND status = "active"
SORT priority ASC
``````

## Inbox / Needs Review

``````dataview
TABLE type, status, file.folder, file.mtime AS updated
FROM "GenAI"
WHERE status = "inbox" OR status = "review"
SORT file.mtime DESC
``````

## Recently Updated

``````dataview
TABLE type, status, file.mtime AS updated
FROM "GenAI"
WHERE file.name != "_034 Gen AI"
SORT file.mtime DESC
LIMIT 20
``````

## Maintenance

- [ ] Review [[_Inbox/Inbox|Inbox]]
- [ ] Add backlinks to new notes
- [ ] Update [[_Indexes/GenAI Roadmap|Roadmap]] progress
- [ ] Archive outdated notes
- [ ] Check broken links monthly
"@

# Fix dataview fences (here-strings cannot contain triple backticks easily in all PS versions)
$mainIndexContent = $mainIndexContent -replace '``````dataview', '```dataview' -replace '``````', '```'

Write-MarkdownFile -Path $MainIndex -Content $mainIndexContent

# ---------------------------------------------------------------------------
# Sub-indexes
# ---------------------------------------------------------------------------
$roadmapContent = @"
---
title: GenAI Roadmap
type: index
status: active
tags:
  - genai
  - genai/roadmap
created: $Today
updated: $Today
---

# GenAI Roadmap

Parent: [[_034 Gen AI]]

## Already Using

- [x] [[Tools/Ollama|Ollama]]
- [x] [[Tools/Weaviate|Weaviate]]
- [x] [[Tools/OpenRouter|OpenRouter]]
- [x] [[Tools/Dify|Dify]]
- [x] [[Tools/Anthropic SDK|Anthropic SDK]]
- [x] [[Tools/bge-m3|bge-m3]]
- [x] [[Tools/Docker Compose|Docker Compose]]

## High Priority — Must Learn

- [ ] [[Tools/Instructor|Instructor]]
- [ ] [[Tools/RAGAS|RAGAS]]
- [ ] [[Tools/Unsloth|Unsloth]]
- [ ] [[Tools/LiteLLM|LiteLLM]]
- [ ] [[Tools/LangGraph|LangGraph]]
- [ ] [[Tools/Qdrant|Qdrant]]
- [ ] [[Tools/LangSmith|LangSmith]]
- [ ] [[Tools/FastAPI|FastAPI]]
- [ ] [[Tools/vLLM|vLLM]]
- [ ] [[Tools/DeepEval|DeepEval]]

## Phase 0 — Foundations

- [ ] [[01 Foundations/Transformers|Transformers]]
- [ ] [[01 Foundations/Embeddings|Embeddings]]
- [ ] [[01 Foundations/Tokenization|Tokenization]]
- [ ] [[01 Foundations/LLM Architecture|LLM Architecture]]

## Phase 1 — Structured Outputs, Eval, Fine-Tuning

- [ ] [[05 Structured Outputs/Instructor Patterns|Instructor project]]
- [ ] [[06 Evaluation/RAGAS Harness|RAGAS evaluation harness]]
- [ ] [[07 Fine-Tuning/Unsloth Project|Unsloth fine-tune project]]
- [ ] [[09 APIs and Providers/LiteLLM Router|LiteLLM model router]]

## Phase 2 — Agents, Vector Search, Observability

- [ ] [[04 Agents/LangGraph Research Agent|LangGraph research agent]]
- [ ] [[03 RAG/Qdrant Migration|Qdrant RAG migration]]
- [ ] [[06 Evaluation/Observability Setup|LangSmith / Phoenix setup]]

## Phase 3 — Production APIs and Serving

- [ ] [[10 Deployment/FastAPI GenAI Service|FastAPI GenAI service]]
- [ ] [[08 Local Inference/vLLM Serving|vLLM serving]]
- [ ] [[06 Evaluation/DeepEval Regression Suite|DeepEval regression suite]]

## Phase 4 — Capstone

- [ ] [[Projects/Project - Production RAG Agent Platform|Production RAG Agent Platform]]

## Recommended Learning Order

1. Instructor
2. RAGAS
3. Unsloth
4. LiteLLM
5. LangGraph
6. Qdrant
7. LangSmith / Phoenix
8. FastAPI
9. vLLM
10. DeepEval
11. Multimodal
12. Capstone
"@

Write-MarkdownFile -Path (Join-Path $GenAiRoot "_Indexes\GenAI Roadmap.md") -Content $roadmapContent

$subIndexes = @{
    "GenAI Tools.md" = @"
---
title: GenAI Tools
type: index
status: active
tags: [genai, genai/tools]
created: $Today
updated: $Today
---

# GenAI Tools

Parent: [[_034 Gen AI]]

## Already Using

- [[Tools/Ollama|Ollama]]
- [[Tools/Weaviate|Weaviate]]
- [[Tools/OpenRouter|OpenRouter]]
- [[Tools/Dify|Dify]]
- [[Tools/Anthropic SDK|Anthropic SDK]]
- [[Tools/bge-m3|bge-m3]]
- [[Tools/Docker Compose|Docker Compose]]

## High Priority

- [[Tools/Instructor|Instructor]]
- [[Tools/RAGAS|RAGAS]]
- [[Tools/Unsloth|Unsloth]]
- [[Tools/LiteLLM|LiteLLM]]
- [[Tools/LangGraph|LangGraph]]
- [[Tools/Qdrant|Qdrant]]
- [[Tools/LangSmith|LangSmith]]
- [[Tools/FastAPI|FastAPI]]
- [[Tools/vLLM|vLLM]]
- [[Tools/DeepEval|DeepEval]]

## All Tools

``````dataview
TABLE status, areas, file.mtime AS updated
FROM "GenAI/Tools"
WHERE type = "tool"
SORT file.name ASC
``````
"@
    "GenAI Concepts.md" = @"
---
title: GenAI Concepts
type: index
status: active
tags: [genai, genai/concepts]
created: $Today
updated: $Today
---

# GenAI Concepts

Parent: [[_034 Gen AI]]

``````dataview
TABLE status, area, file.mtime AS updated
FROM "GenAI"
WHERE type = "concept"
SORT file.name ASC
``````
"@
    "GenAI Projects.md" = @"
---
title: GenAI Projects
type: index
status: active
tags: [genai, genai/projects]
created: $Today
updated: $Today
---

# GenAI Projects

Parent: [[_034 Gen AI]]

``````dataview
TABLE status, priority, areas, file.mtime AS updated
FROM "GenAI/Projects"
WHERE type = "project"
SORT priority ASC
``````
"@
    "GenAI Papers.md" = @"
---
title: GenAI Papers
type: index
status: active
tags: [genai, genai/papers]
created: $Today
updated: $Today
---

# GenAI Papers

Parent: [[_034 Gen AI]]

``````dataview
TABLE status, year, file.mtime AS updated
FROM "GenAI/Papers"
WHERE type = "paper"
SORT year DESC
``````
"@
    "GenAI Prompts.md" = @"
---
title: GenAI Prompts
type: index
status: active
tags: [genai, genai/prompts]
created: $Today
updated: $Today
---

# GenAI Prompts

Parent: [[_034 Gen AI]]

``````dataview
TABLE status, use_case, file.mtime AS updated
FROM "GenAI"
WHERE type = "prompt"
SORT file.mtime DESC
``````
"@
}

foreach ($entry in $subIndexes.GetEnumerator()) {
    $content = $entry.Value -replace '``````dataview', '```dataview' -replace '``````', '```'
    Write-MarkdownFile -Path (Join-Path $GenAiRoot ("_Indexes\" + $entry.Key)) -Content $content
}

Write-MarkdownFile -Path (Join-Path $GenAiRoot "_Inbox\Inbox.md") -Content @"
---
title: GenAI Inbox
type: inbox
status: active
tags: [genai, genai/inbox]
created: $Today
updated: $Today
---

# GenAI Inbox

Capture uncategorized notes here. Review weekly and move to the right folder.

## Quick Capture

- [ ] 
"@

# ---------------------------------------------------------------------------
# MOC files per phase folder
# ---------------------------------------------------------------------------
Write-Step "Writing phase MOC files"

function New-MocContent {
    param([string]$Title, [string]$Folder, [string[]]$Links)
    $linkBlock = ($Links | ForEach-Object { "- [[$($_)]]" }) -join "`n"
    return @"
---
title: $Title
type: moc
status: active
tags: [genai, moc]
created: $Today
updated: $Today
---

# $Title

Parent: [[_034 Gen AI]]

## Notes in this area

$linkBlock

## All notes

``````dataview
LIST
FROM "GenAI/$Folder"
WHERE file.name != "_MOC $Title"
SORT file.name ASC
``````
"@
}

$mocs = @(
    @{ File = "01 Foundations\_MOC Foundations.md"; Title = "Foundations"; Folder = "01 Foundations"; Links = @("Transformers", "Embeddings", "Tokenization", "LLM Architecture") }
    @{ File = "02 Prompt Engineering\_MOC Prompt Engineering.md"; Title = "Prompt Engineering"; Folder = "02 Prompt Engineering"; Links = @("Prompt Patterns", "Chain of Thought", "System Prompts") }
    @{ File = "03 RAG\_MOC RAG.md"; Title = "RAG"; Folder = "03 RAG"; Links = @("RAG Overview", "Chunking Strategies", "Hybrid Search", "Qdrant Migration") }
    @{ File = "04 Agents\_MOC Agents.md"; Title = "Agents"; Folder = "04 Agents"; Links = @("Agent Architecture", "Tool Calling", "LangGraph Research Agent") }
    @{ File = "05 Structured Outputs\_MOC Structured Outputs.md"; Title = "Structured Outputs"; Folder = "05 Structured Outputs"; Links = @("Instructor Patterns", "Pydantic for LLMs") }
    @{ File = "06 Evaluation\_MOC Evaluation.md"; Title = "Evaluation"; Folder = "06 Evaluation"; Links = @("RAGAS Harness", "DeepEval Regression Suite", "Observability Setup") }
    @{ File = "07 Fine-Tuning\_MOC Fine-Tuning.md"; Title = "Fine-Tuning"; Folder = "07 Fine-Tuning"; Links = @("LoRA", "QLoRA", "Unsloth Project") }
    @{ File = "08 Local Inference\_MOC Local Inference.md"; Title = "Local Inference"; Folder = "08 Local Inference"; Links = @("Ollama Notes", "vLLM Serving") }
    @{ File = "09 APIs and Providers\_MOC APIs and Providers.md"; Title = "APIs and Providers"; Folder = "09 APIs and Providers"; Links = @("LiteLLM Router", "OpenRouter Notes") }
    @{ File = "10 Deployment\_MOC Deployment.md"; Title = "Deployment"; Folder = "10 Deployment"; Links = @("FastAPI GenAI Service", "Docker Compose Notes") }
    @{ File = "11 Multimodal\_MOC Multimodal.md"; Title = "Multimodal"; Folder = "11 Multimodal"; Links = @("Vision Language Models", "Document Intelligence") }
    @{ File = "12 Safety and Guardrails\_MOC Safety and Guardrails.md"; Title = "Safety and Guardrails"; Folder = "12 Safety and Guardrails"; Links = @("Hallucinations", "Prompt Injection", "Guardrails") }
)

foreach ($moc in $mocs) {
    $content = (New-MocContent -Title $moc.Title -Folder $moc.Folder -Links $moc.Links) -replace '``````dataview', '```dataview' -replace '``````', '```'
    Write-MarkdownFile -Path (Join-Path $GenAiRoot $moc.File) -Content $content
}

# ---------------------------------------------------------------------------
# Starter notes (concepts, tools, projects)
# ---------------------------------------------------------------------------
Write-Step "Writing starter notes"

function New-Note {
    param(
        [string]$RelativePath,
        [string]$Title,
        [string]$Type,
        [string]$Status = "inbox",
        [string[]]$Tags = @("genai"),
        [string]$Body = ""
    )
    $tagYaml = ($Tags | ForEach-Object { "  - $_" }) -join "`n"
    $content = @"
---
title: $Title
type: $Type
status: $Status
tags:
$tagYaml
created: $Today
updated: $Today
---

# $Title

$Body
"@
    Write-MarkdownFile -Path (Join-Path $GenAiRoot $RelativePath) -Content $content
}

# Foundation concepts
New-Note "01 Foundations\Transformers.md" "Transformers" "concept" "inbox" @("genai", "genai/foundations") "## Summary`n`n## Why It Matters`n`n## Key Ideas`n`n## Related`n- [[_MOC Foundations]]"
New-Note "01 Foundations\Embeddings.md" "Embeddings" "concept" "inbox" @("genai", "genai/foundations") "## Summary`n`n## Why It Matters`n`n## Related`n- [[_MOC Foundations]]"
New-Note "01 Foundations\Tokenization.md" "Tokenization" "concept" "inbox" @("genai", "genai/foundations") "## Summary`n`n## Related`n- [[_MOC Foundations]]"
New-Note "01 Foundations\LLM Architecture.md" "LLM Architecture" "concept" "inbox" @("genai", "genai/foundations") "## Summary`n`n## Related`n- [[_MOC Foundations]]"

# Tools — already using
$existingTools = @(
    @{ Name = "Ollama"; Status = "active" }
    @{ Name = "Weaviate"; Status = "active" }
    @{ Name = "OpenRouter"; Status = "active" }
    @{ Name = "Dify"; Status = "active" }
    @{ Name = "Anthropic SDK"; Status = "active" }
    @{ Name = "bge-m3"; Status = "active" }
    @{ Name = "Docker Compose"; Status = "active" }
)
foreach ($t in $existingTools) {
    New-Note ("Tools\" + $t.Name + ".md") $t.Name "tool" $t.Status @("genai", "genai/tool") "## What It Does`n`n## Setup Notes`n`n## Related`n- [[_Indexes/GenAI Tools]]"
}

# Tools — high priority
$priorityTools = @("Instructor", "RAGAS", "Unsloth", "LiteLLM", "LangGraph", "Qdrant", "LangSmith", "FastAPI", "vLLM", "DeepEval")
foreach ($t in $priorityTools) {
    New-Note ("Tools\" + $t + ".md") $t "tool" "inbox" @("genai", "genai/tool", "status/todo") "## What It Does`n`n## When To Use It`n`n## Setup`n`n## Related`n- [[_Indexes/GenAI Tools]]`n- [[_Indexes/GenAI Roadmap]]"
}

# Project stubs
New-Note "Projects\Project - Production RAG Agent Platform.md" "Project - Production RAG Agent Platform" "project" "active" @("genai", "genai/project") @"
## Goal

Build a full-stack GenAI system: FastAPI + LiteLLM + RAG + LangGraph + eval + observability.

## Checklist

- [ ] FastAPI backend
- [ ] LiteLLM router
- [ ] Qdrant or Weaviate
- [ ] bge-m3 embeddings
- [ ] LangGraph agent
- [ ] Instructor structured outputs
- [ ] RAGAS / DeepEval
- [ ] LangSmith / Phoenix
- [ ] Docker Compose

## Related Tools

- [[Tools/FastAPI]]
- [[Tools/LiteLLM]]
- [[Tools/LangGraph]]
- [[Tools/Qdrant]]
"@

New-Note "05 Structured Outputs\Instructor Patterns.md" "Instructor Patterns" "project" "inbox" @("genai", "genai/project") "## Goal`nBuild structured extraction with Instructor + Pydantic.`n`n## Related`n- [[Tools/Instructor]]"
New-Note "06 Evaluation\RAGAS Harness.md" "RAGAS Harness" "project" "inbox" @("genai", "genai/project") "## Goal`nEvaluate RAG with RAGAS metrics.`n`n## Related`n- [[Tools/RAGAS]]"
New-Note "07 Fine-Tuning\Unsloth Project.md" "Unsloth Project" "project" "inbox" @("genai", "genai/project") "## Goal`nFine-tune a small model with Unsloth.`n`n## Related`n- [[Tools/Unsloth]]"
New-Note "04 Agents\LangGraph Research Agent.md" "LangGraph Research Agent" "project" "inbox" @("genai", "genai/project") "## Goal`nMulti-step research agent with tools and memory.`n`n## Related`n- [[Tools/LangGraph]]"
New-Note "03 RAG\Qdrant Migration.md" "Qdrant Migration" "project" "inbox" @("genai", "genai/project") "## Goal`nRebuild RAG backend with Qdrant and compare to Weaviate.`n`n## Related`n- [[Tools/Qdrant]]"
New-Note "10 Deployment\FastAPI GenAI Service.md" "FastAPI GenAI Service" "project" "inbox" @("genai", "genai/project") "## Goal`nExpose RAG/agent workflows via FastAPI.`n`n## Related`n- [[Tools/FastAPI]]"

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
Write-Step "Writing templates"

$templates = @{
    "Template - Concept.md" = @"
---
title: <% tp.file.title %>
type: concept
status: inbox
area:
tags:
  - genai
  - type/concept
created: <% tp.date.now("YYYY-MM-DD") %>
updated: <% tp.date.now("YYYY-MM-DD") %>
---

# <% tp.file.title %>

## Summary

## Why It Matters

## Key Ideas

## Related Notes

## Practical Usage

## Questions
"@
    "Template - Tool.md" = @"
---
title: <% tp.file.title %>
type: tool
status: inbox
tags:
  - genai
  - genai/tool
created: <% tp.date.now("YYYY-MM-DD") %>
updated: <% tp.date.now("YYYY-MM-DD") %>
---

# <% tp.file.title %>

## What It Does

## When To Use It

## Setup

## Example Usage

## Strengths

## Weaknesses

## Related Projects
"@
    "Template - Project.md" = @"
---
title: <% tp.file.title %>
type: project
status: active
priority: 2
areas: []
tags:
  - genai
  - genai/project
created: <% tp.date.now("YYYY-MM-DD") %>
updated: <% tp.date.now("YYYY-MM-DD") %>
---

# <% tp.file.title %>

## Goal

## Architecture

## Tools

## Implementation Checklist

- [ ] 

## Evaluation

## Lessons Learned

## Related Notes
"@
    "Template - Paper.md" = @"
---
title: <% tp.file.title %>
type: paper
status: reading
authors: []
year:
tags:
  - genai
  - type/paper
created: <% tp.date.now("YYYY-MM-DD") %>
updated: <% tp.date.now("YYYY-MM-DD") %>
---

# <% tp.file.title %>

## Core Contribution

## Problem

## Method

## Results

## What I Can Use Practically

## Related Notes
"@
}

foreach ($entry in $templates.GetEnumerator()) {
    Write-MarkdownFile -Path (Join-Path $GenAiRoot ("Templates\" + $entry.Key)) -Content $entry.Value
}

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Vault:     $GenAiRoot"
Write-Host "Main index: $MainIndex"
if (Test-Path -LiteralPath $backupRoot) {
    Write-Host "Backup:    $backupRoot"
}
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Open Obsidian and refresh the GenAI folder."
Write-Host "  2. Install plugins: Dataview, Templater, QuickAdd, Linter."
Write-Host "  3. Point Templater to: $GenAiRoot\Templates"
Write-Host "  4. Review _034 Gen AI.md and merge any content from your old index."
Write-Host "  5. Move existing notes into the new folders gradually."
