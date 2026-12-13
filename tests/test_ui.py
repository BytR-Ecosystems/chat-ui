"""Playwright end-to-end test of the chat-ui classroom app.

Run:  .venv-test/bin/python tests/test_ui.py
Base URL: http://192.168.0.141:8781/chat/  (LAN source IP -> no auth needed)
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

BASE = "http://192.168.0.141:8781/chat/"
SHOT = Path(__file__).parent / "last-shot.png"
NICK = "Playwright"

prompt_answers = []  # FIFO of answers for window.prompt()
pass_count = fail_count = 0


def ok(name, cond, extra=""):
    global pass_count, fail_count
    if cond:
        pass_count += 1
        print(f"  PASS  {name}")
    else:
        fail_count += 1
        print(f"  FAIL  {name} {extra}")


with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    def on_dialog(d):
        if prompt_answers:
            d.accept(prompt_answers.pop(0))
        else:
            d.accept("")

    page.on("dialog", on_dialog)

    # ── 1. load ─────────────────────────────────────────────────────────────
    print("1. load (LAN, geen login)")
    page.goto(BASE, wait_until="networkidle")
    ok("geen redirect naar login", "/login" not in page.url, f"url={page.url}")
    ok("sidebar zichtbaar", page.locator("#sidebar").is_visible())
    ok("project in selector", page.locator("#project-select option").count() >= 1)
    ok("LAN-badge", page.locator("#access-badge").inner_text().strip() == "LAN")

    # ── 2. nickname ─────────────────────────────────────────────────────────
    print("2. nickname-vraag")
    prompt_answers.append(NICK)
    page.locator("#nick").click()
    page.wait_for_timeout(300)
    ok("naam bewaard", NICK in page.locator("#nick").inner_text())

    # ── 3. new project ──────────────────────────────────────────────────────
    print("3. project aanmaken")
    prompt_answers.append("PW Test")
    page.locator('.project-row .btn-mini[title="Nieuw project"]').click()
    page.wait_for_timeout(500)
    ok("project geselecteerd", page.locator("#project-select option").last.inner_text() == "PW Test")

    # ── 4. chat: send + stream ──────────────────────────────────────────────
    print("4. chat versturen + streaming")
    page.locator(".btn-new").click()
    page.wait_for_timeout(300)
    page.locator("#msg-input").fill("Zeg hallo in precies vijf woorden.")
    page.locator("#send-btn").click()
    ai = page.locator(".msg-wrap.ai").last
    ai.wait_for(state="visible", timeout=10000)
    page.wait_for_function(
        "() => { const l = document.querySelector('#messages .msg-wrap.ai:last-of-type'); "
        "return l && l.querySelector('.msg-text') && l.querySelector('.msg-text').textContent.trim().length > 3; }",
        timeout=90000)
    ok("AI-antwoord gestreamd", len(ai.locator(".msg-text").inner_text().strip()) > 3)
    page.wait_for_timeout(300)
    ok("sessie in zijbalk", page.locator("#conv-list .conv-item").count() >= 1)

    # ── 5. document upload + indexering ─────────────────────────────────────
    print("5. document upload (→ projectbibliotheek)")
    doc = Path("/tmp/pw-doc.md")
    doc.write_text("# Les 42\nDe kwantumvlieg loopt in een superpositie-spiraal met frequentie 7 hz.\n")
    page.locator("#doc-input").set_input_files(str(doc))
    page.wait_for_selector("#docs-list .status-dot.ready", timeout=30000)
    ok("doc gearchiveerd (ready)", page.locator("#docs-list .status-dot.ready").count() >= 1)
    ok("docnaam in lijst", "pw-doc.md" in page.locator("#docs-list").inner_text())

    # ── 6. zoek in documenten ───────────────────────────────────────────────
    print("6. semantische search")
    page.locator('#sec-docs button[title="Doorzoek documenten"]').click()
    expect(page.locator("#modal-back")).to_be_visible()
    page.locator("#search-input").fill("wat is de frequentie van de kwantumvlieg?")
    page.locator("#modal .btn-topbar:has-text('Zoeken')").click()
    page.wait_for_selector("#search-results .hit", timeout=30000)
    ok("zoekresultaat met snippet", "superpositie" in page.locator("#search-results").inner_text().lower()
       or "kwantumvlieg" in page.locator("#search-results").inner_text().lower())
    page.locator("#modal .btn-topbar:has-text('✕')").click()

    # ── 7. model slaat document op (save_artifact tool) ─────────────────────
    print("7. 'sla dit op' → tool-call → artefact zichtbaar in chat")
    page.locator("#msg-input").fill("Sla deze zin als pw-notitie.txt op: De kwantumvlieg vliegt in een spiraal.")
    page.locator("#send-btn").click()
    page.wait_for_selector(".src-chip.art", timeout=120000)
    ok("artefact-chip in bericht", "pw-notitie.txt" in page.locator(".src-chip.art").last.inner_text())
    ok("artefact in zijbalk", "pw-notitie.txt" in page.locator("#art-list").inner_text())
    ok("toast bij opslaan", "Artefact opgeslagen" in page.locator("#toast").inner_text())

    # ── 8. codeblok → 💾 bewaar-knop ────────────────────────────────────────
    print("8. codeblok bewaren via 💾")
    page.locator("#msg-input").fill("Geef een kort python snippet dat 'hi' printt.")
    page.locator("#send-btn").click()
    page.wait_for_selector(".msg-wrap.ai:last-of-type .msg-content pre", timeout=90000)
    prompt_answers.append("hi.py")
    page.locator(".msg-wrap.ai:last-of-type .msg-content .save-btn").click()
    page.wait_for_timeout(500)
    ok("hi.py in artefacten", "hi.py" in page.locator("#art-list").inner_text())

    # ── 9. compactie (echt: ≥9 berichten → samenvatting) ────────────────────
    print("9. compactie via 🗜 (samenvatting van oudste berichten)")
    for i in range(3):
        page.locator("#msg-input").fill(f"Vraag {i}: antwoord met maar één woord, bijv. 'ok'.")
        page.locator("#send-btn").click()
        page.wait_for_function(
            "() => { const l = document.querySelector('#messages .msg-wrap.ai:last-of-type'); "
            "return l && l.querySelector('.msg-text') && l.querySelector('.msg-text').textContent.trim().length > 0 "
            "&& !document.querySelector('#messages .cursor'); }",
            timeout=90000)
        page.wait_for_timeout(400)
    page.locator('.btn-topbar[title*="Verkort"]').click()
    page.wait_for_function(
        "() => /gecomprimeerd/i.test(document.querySelector('#toast').textContent)", timeout=90000)
    ok("compactie-toast 'Gecomprimeerd'", True)
    sid2 = page.evaluate("sid")
    s2 = page.request.get(f"{BASE}api/projects/{page.evaluate('pid')}/sessions/{sid2}").json()
    ok("summary_upto > 0", s2.get("summary_upto", 0) > 0, f"upto={s2.get('summary_upto')}")
    ok("samenvatting aanwezig", len(s2.get("summary", "")) > 30)

    # ── 10. sessie herladen (server-side) ───────────────────────────────────
    print("10. sessie herladen toont artefact-chips + bronnen")
    page.reload(wait_until="networkidle")
    page.wait_for_selector("#conv-list .conv-item", timeout=10000)
    page.locator("#conv-list .conv-item").first.click()
    page.wait_for_timeout(800)
    ok("artefact-chip na herladen", page.locator(".src-chip.art").count() >= 1)

    # ── 11. logout-link & health ────────────────────────────────────────────
    print("11. logout + health")
    ok("logout-link", page.locator('a[href="/chat/logout"]').count() == 1)

    page.screenshot(path=str(SHOT), full_page=False)
    browser.close()

print(f"\n== {pass_count} geslaagd, {fail_count} mislukt ==")
sys.exit(1 if fail_count else 0)
