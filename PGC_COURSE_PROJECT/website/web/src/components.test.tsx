import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { Card, Chart, DataTable, Label, useTitle } from "./components";
import { fmt } from "./format";
import lab from "./fixtures/lab.json";
import type { Card as CardT, Lab } from "./types";

const plotly = vi.hoisted(() => ({ react: vi.fn(() => Promise.resolve()), purge: vi.fn() }));
vi.mock("plotly.js-dist-min", () => ({ default: plotly }));

const L = lab as unknown as Lab;

test("D13_label_is_words_plus_an_icon", () => {
  const card = L.cards.find((c) => c.label)!;
  render(<Label label={card.label!} />);
  const el = screen.getByTestId("label");
  expect(el).toHaveTextContent(card.label!.words);
  expect(el.querySelector("svg")).not.toBeNull();
});

test("D5_code_columns_use_the_code_font_class_and_numbers_align_right", () => {
  const t = L.cards.flatMap((c) => c.tables).find((x) => x.columns[0].code)!;
  const { container } = render(<DataTable table={t} />);
  const first = container.querySelector("tbody tr td");
  expect(t.columns[0].code).toBe(true);
  expect(first).toHaveClass("code");
  const numCol = t.columns.findIndex((c) => c.numeric);
  expect(container.querySelectorAll("tbody tr")[0].children[numCol]).toHaveClass("num");
});

test("A1_chart_draws_the_python_figure_with_plotly", async () => {
  const card = L.cards.find((c) => c.chart)!;
  render(<Chart figure={card.chart!} title={card.title!} />);
  await waitFor(() => expect(plotly.react).toHaveBeenCalledWith(expect.any(HTMLElement), card.chart!.data, card.chart!.layout, expect.any(Object)));
  expect(screen.getByRole("img", { name: card.title })).toBeInTheDocument();
});

test("S2_card_shows_api_text_only", () => {
  const card = L.cards[0] as CardT;
  render(<MemoryRouter><Card card={card} /></MemoryRouter>);
  if (card.title) expect(screen.getByRole("heading", { name: card.title })).toBeInTheDocument();
  card.body.forEach((p) => expect(screen.getByText(p.text, { exact: false })).toBeInTheDocument());
});

test("D18_page_sets_its_own_title", () => {
  function P() { useTitle(L.doc_title); return null; }
  render(<P />);
  expect(document.title).toBe(L.doc_title);
});

test("fmt_matches_python_fmt", () => {
  expect([fmt(10), fmt(2.5), fmt(0), fmt(3.456)]).toEqual([String(10), String(2.5), String(0), String(3.46)]);
});
