import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
    # The parser: Reactome BioPAX to cascade graphs

    `reactome_graphs` turns Reactome's BioPAX Level 3 exports into directed graphs
    that keep the things a flat protein-protein graph throws away: **which inputs a
    reaction needs**, **whether a group is an AND or an OR**, and **what order
    reactions happen in**.

    This notebook is the reference for that output. It runs against the prebuilt
    corpus, so everything below is measured, not quoted.

    There are two ways in:

    | | entry point | cost |
    |---|---|---|
    | parse BioPAX yourself | `ReactomeBioPAX().parse_biopax_into_networkx(...)` | minutes per top-level pathway |
    | load the built corpus | `load_cascades()` | under a second |

    The second is what every benchmark in this repo uses, and what this notebook
    uses. The first is covered at the end.
    """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""## 1. Loading the corpus""")
    return


@app.cell
def _():
    import warnings

    warnings.filterwarnings("ignore")

    from reactome_graphs import load_cascades

    cascades = load_cascades()
    by_id = {C.graph["id"]: C for C in cascades}
    len(cascades)
    return by_id, cascades


@app.cell
def _(mo):
    mo.md(
        r"""
    A **cascade** is one connected, coherently ordered piece of a Reactome pathway.
    Pathways are cut into them because a top-level pathway is often several
    unrelated flows sharing a name.

    Each cascade is a `networkx.MultiDiGraph` whose `.graph` dict carries its
    summary:
    """
    )
    return


@app.cell
def _(by_id):
    tcr = by_id["R-HSA-202403"]
    dict(tcr.graph)
    return (tcr,)


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 2. Nodes: `kind`, then `logic`

    There is **no `node_type` attribute**. Every node carries `kind`, one of
    `entity` or `reaction`, and the heterogeneity is expressed by `kind` plus
    `logic` plus `entity_type` / `event_type`.

    `logic` is the part that matters for simulation:

    | kind | logic | means |
    |---|---|---|
    | entity | `None` | a plain molecule |
    | entity | `AND` | a **complex**: every component required |
    | entity | `OR` | a **set**: any one member suffices |
    | reaction | `AND` | every input and the catalyst required |
    """
    )
    return


@app.cell
def _(cascades):
    import collections

    kinds = collections.Counter(
        (d.get("kind"), d.get("logic")) for C in cascades for _, d in C.nodes(data=True)
    )
    kinds
    return (collections,)


@app.cell
def _(collections, cascades):
    etypes = collections.Counter(
        d.get("entity_type")
        for C in cascades
        for _, d in C.nodes(data=True)
        if d.get("kind") == "entity"
    )
    etypes.most_common()
    return


@app.cell
def _(tcr):
    # a protein, a complex and a reaction, side by side
    def example(C, pred):
        return next((n, dict(d)) for n, d in C.nodes(data=True) if pred(d))

    protein = example(tcr, lambda d: d.get("entity_type") == "protein")
    complex_ = example(tcr, lambda d: d.get("logic") == "AND" and d.get("kind") == "entity")
    reaction = example(tcr, lambda d: d.get("kind") == "reaction")
    protein
    return complex_, reaction


@app.cell
def _(complex_):
    complex_
    return


@app.cell
def _(reaction):
    reaction
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 3. Edges: direction is the thing to get right

    | type | direction | means |
    |---|---|---|
    | `component` | component → complex | all required (AND) |
    | `member` | member → set | any one suffices (OR) |
    | `input` | entity → reaction | consumed |
    | `output` | reaction → entity | produced |
    | `next_step` | reaction → reaction | the flow layer, carries `flow` |
    | `catalyst` | entity → reaction | required to run it |
    | `regulator` | entity → reaction | carries `control_type` |

    **`member` and `component` run child → parent.** A set's members are its
    **in**-edges, not its successors. Iterating `C.successors(set_node)` to find
    the alternatives gives nothing, silently.

    The edge kind is the **MultiDiGraph key**, and the data attribute is `type`.
    `d.get("kind")` on an edge returns `None` for every edge in the corpus.
    """
    )
    return


@app.cell
def _(collections, cascades):
    edge_types = collections.Counter(
        d.get("type") for C in cascades for _, _, d in C.edges(data=True)
    )
    edge_types.most_common()
    return


@app.cell
def _(tcr):
    # the right way round: a set's alternatives are its predecessors
    sets = [n for n, d in tcr.nodes(data=True) if d.get("logic") == "OR"]
    if sets:
        s = sets[0]
        members = [u for u, _, d in tcr.in_edges(s, data=True) if d.get("type") == "member"]
        out = {"set": s, "members": members, "successors": list(tcr.successors(s))[:3]}
    else:
        out = "no OR sets in this cascade"
    out
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 4. What a reaction needs

    `requirements_by_need(C)` gives `{reaction: {need: {producers}}}` — for each
    reaction, what it needs, and which upstream reactions could supply each need.
    A reaction fires when **every** need is met by **some** producer that has
    already fired. This is the structure the simulator and the RL environment
    both read.

    (There is also `requirements(G, node)`, which answers the simpler
    per-node question: `{"all": [...]}` for an AND node, `{"any": [...]}` for a set.)
    """
    )
    return


@app.cell
def _(tcr):
    from reactome_graphs.propagate import requirements_by_need

    reqs = requirements_by_need(tcr)
    a_reaction = max(reqs, key=lambda r: len(reqs[r]))
    {
        "reaction": tcr.nodes[a_reaction].get("name"),
        "needs": len(reqs[a_reaction]),
        "first two, with the reactions that could supply them": {
            str(k): sorted(v)[:2] for k, v in list(reqs[a_reaction].items())[:2]
        },
    }
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 5. Order: `step` and the `next_step` layer

    Reactome's `PathwayStep` chains give a partial order. `assign_steps` turns it
    into an integer `step` per reaction — the longest path through the `next_step`
    graph, with cycles collapsed.

    `step` is **pseudo-time, not distance from anything**. A reaction at step 20 is
    at the end of a long chain of upstream reactions; it is not necessarily far
    from any particular gene.
    """
    )
    return


@app.cell
def _(collections, tcr):
    steps = collections.Counter(
        d.get("step") for _, d in tcr.nodes(data=True) if d.get("kind") == "reaction"
    )
    {"steps": tcr.graph["steps"], "reactions per step": dict(sorted(steps.items()))}
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 6. Propagation: what actually fires

    `scenario(C, **perturbation)` runs the boolean simulation and returns a dict
    with `status` (per reaction), `counts` and `last_step`. A reaction `fires` when
    every need is met and a producer of each need has already fired; otherwise it
    is `absent`, `cut` (the upstream died) or `blocked`.

    Note the shape: `scenario(...)["status"]`, not `scenario(...)` itself.
    """
    )
    return


@app.cell
def _(tcr):
    from reactome_graphs import scenario

    wt = scenario(tcr)
    wt["counts"]
    return scenario, wt


@app.cell
def _(scenario, tcr, wt):
    ko = scenario(tcr, genes=["ZAP70"])
    lost = [r for r in wt["status"] if wt["status"][r] == "fires" and ko["status"][r] != "fires"]
    {
        "wild type fires": wt["counts"]["fires"],
        "after ZAP70 knockout": ko["counts"],
        "reactions lost": len(lost),
    }
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    That is the whole point of keeping AND/OR explicit. A knockout does not just
    delete a node: it removes a protein, which empties a complex that needed it,
    which starves the reactions that needed the complex — while any reaction whose
    need is an OR set with a surviving member carries on.

    Other perturbations take the same form: `scenario(C, inhibit=[...])`,
    `scenario(C, agonise=[...])`, and cell context via `context_subgraph`.
    """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 7. Disease variants

    `load_disease()` gives the cascades that carry curated disease variants, laid
    over the normal graph by `overlay_disease`. It returns a **dict keyed by
    cascade id**, not a list. Variant nodes are linked to the entity they are a
    variant of by `variant_of` edges carrying `effect` and `failed`.
    """
    )
    return


@app.cell
def _():
    from reactome_graphs import load_disease

    disease = load_disease()          # a dict, keyed by cascade id
    d_tp53 = disease["R-HSA-3700989"]
    variants = [
        (u, v, d.get("effect"))
        for u, v, d in d_tp53.edges(data=True)
        if d.get("type") == "variant_of"
    ]
    {
        "cascades with variants": len(disease),
        "example": d_tp53.graph["name"],
        "variant_of edges": len(variants),
    }
    return (variants,)


@app.cell
def _(variants):
    variants[:5]
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 8. Parsing BioPAX yourself

    Everything above used the prebuilt corpus. To go from Reactome's XML instead:

    ```python
    from reactome_graphs import ReactomeBioPAX

    parser = ReactomeBioPAX(uniprot_accession_num=True)
    G = parser.parse_biopax_into_networkx("R-HSA-168256")   # id, path, URL or bytes
    ```

    A bare stable ID is downloaded and cached under `data/biopax3/`. Useful
    arguments: `reaction_partners` (co-participant edges), `include_complexes`
    (keep complexes as nodes, or dissolve them into co-membership edges),
    `include_regulation`.

    To build the whole corpus — parse every top-level pathway, merge, label flow,
    repair links and cut into cascades:

    ```bash
    python -m reactome_graphs.cascades          # -> data/cascades/cascades.pkl
    python -m reactome_graphs.disease_corpus    # -> data/cascades/cascades_disease.pkl
    ```

    This takes hours and needs the 28 per-pathway BioPAX exports in
    `data/biopax3/` (`scripts/download_data.sh biopax3`).

    **A rebuild today does not reproduce the corpus above.** The committed numbers
    come from exports dated September 2025; Reactome is several releases past that,
    and a rebuild shifts every count. Pin with `REACTOME_RELEASE`, and re-measure
    rather than carrying old numbers forward.

    A hypergraph form is also available, where each reaction is one hyperedge over
    all its participants: `parse_biopax_into_hypergraph(...)`, needing the
    `hypergraph` extra.
    """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    ## 9. Gotchas worth keeping

    - Edge kind is the **MultiDiGraph key**; the data attribute is `type`. `d.get("kind")`
      on an edge is always `None`.
    - `member` / `component` edges run **child → parent**.
    - `scenario()` returns `{"status", "counts", "last_step"}`, not a bare status dict.
    - `step` is pseudo-time, not distance from a perturbation.
    - Node identity is a **state**, not a gene: `BRAF` and `p-BRAF` are different nodes.
      Use the `gene` attribute to group them.

    Next: `02_gym_env.py` puts an agent on top of this.
    """
    )
    return


if __name__ == "__main__":
    app.run()
