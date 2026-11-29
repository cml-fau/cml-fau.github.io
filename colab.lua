-- "Open in Colab" badges, built from the file name, so every notebook gets one automatically:
--   * at the top of each notebook page (notebooks/NN_*.ipynb), and
--   * next to each link to a notebook on the other pages (the tables of index.qmd).
-- Colab opens the notebook straight from GitHub (branch main), so the link always runs the
-- current version; the first code cell of each notebook fetches plotting.py when on Colab.

local REPO   = "cml-fau/cml-fau.github.io"
local BRANCH = "main"
local BADGE  = "https://colab.research.google.com/assets/colab-badge.svg"
local NOTEBOOK = "^notebooks/%d%d_[^/]+%.ipynb$"

local function badge(path)                     -- path from the repo root
  local url = "https://colab.research.google.com/github/" .. REPO .. "/blob/" .. BRANCH .. "/" .. path
  return pandoc.Link({ pandoc.Image({ pandoc.Str("Open in Colab") }, BADGE) }, url,
                     "Run this notebook on Google Colab", pandoc.Attr("", { "colab-badge" }))
end

local function this_file()                     -- the document being rendered, from the repo root
  local file, root = quarto.doc.input_file, quarto.project.directory
  if not file or not root then return nil end
  file, root = file:gsub("\\", "/"), root:gsub("\\", "/"):gsub("/$", "")
  if file:sub(1, #root + 1) == root .. "/" then return file:sub(#root + 2) end
  return nil
end

local on_notebook_page = (this_file() or ""):match(NOTEBOOK) ~= nil

function Link(el)
  if not on_notebook_page and el.target:match(NOTEBOOK) then
    return { el, pandoc.Space(), badge(el.target) }
  end
end

function Pandoc(doc)
  if on_notebook_page then
    table.insert(doc.blocks, 1, pandoc.Para({ badge(this_file()) }))
  end
  return doc
end
