"""E-01 đến E-14 bằng Playwright, chạy với app đang bật:

    pytest tests/e2e --base-url http://127.0.0.1:8080            (thêm --browser webkit cho gần với iPhone)

Ảnh chụp màn hình lưu ở var/screenshots/<trình duyệt>/.
"""

import os
from pathlib import Path
import re

from playwright.sync_api import Page, expect
import pytest

from tests.conftest import KLTN, WEBAPP
from tests.helpers import fake_dicom

SIZES = [(320, 568), (360, 640), (390, 844), (768, 1024), (1366, 768)]
SHOTS = WEBAPP / "var/screenshots"
DICOM = WEBAPP / "var/test-dicom/L058_203.dcm"
BOX = re.compile(r"^https://aapm\.app\.box\.com/s/eaw4jddb53keg1bptavvvd1sf4x3pe9h/folder/145241239366$")
AXE = os.environ.get("AXE_JS")          # đường dẫn axe.min.js, xem README


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    # Test bỏ qua CSP để Playwright và axe chạy được mã kiểm tra; CSP thật có test riêng (test_csp_has_no_violation)
    return {**browser_context_args, "bypass_csp": True, "locale": "vi-VN"}


def shoot(page: Page, name: str) -> None:
    out = SHOTS / page.context.browser.browser_type.name
    out.mkdir(parents=True, exist_ok=True)
    size = page.viewport_size
    page.screenshot(path=out / f"{name}_{size['width']}x{size['height']}.png", full_page=name != "index")


def wait_done(page: Page) -> None:
    page.wait_for_url("**/runs/*")
    expect(page.locator("#status")).to_be_hidden(timeout=60_000)


def run_sample(page: Page, sample: str = "L064_0091") -> str:
    page.goto("/")
    page.locator(f"input[value='{sample}']").check()
    page.get_by_role("button", name="Chạy thử").click()
    wait_done(page)
    return page.url


def loaded_images(page: Page) -> int:
    page.wait_for_load_state("networkidle")
    return page.locator(".shot img").evaluate_all("els => els.filter(e => e.complete && e.naturalWidth > 0).length")


@pytest.mark.parametrize("size", SIZES)
def test_e01_sample_flow(page: Page, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.goto("/")
    if page.locator("#show-all").is_visible():
        assert page.locator(".tile:visible").count() == 12
        page.locator("#show-all").click()
    assert page.locator(".tile:visible").count() == 100
    shoot(page, "index")
    page.get_by_label("Bệnh nhân").select_option("L064")
    tiles = page.locator(".tile:visible")
    assert tiles.count() == 3 and all("L064" in t for t in tiles.all_inner_texts())
    tiles.nth(1).click()
    expect(page.locator("#picked")).to_have_text(re.compile("L064"))
    page.get_by_role("button", name="Chạy thử").click()
    wait_done(page)
    # 2 góc × (ảnh gốc + 3 phương pháp + 3 bản đồ sai số + 2 sinogram)
    assert loaded_images(page) == 18
    cells = page.locator("[data-metric=psnr]").all_inner_texts()
    assert len(cells) == 6 and all(re.match(r"^\d+,\d\d", c) for c in cells)
    shoot(page, "run")


def test_e02_e06_upload_dicom(page: Page, tmp_path):
    """Tải tệp mẫu về rồi tải lên lại."""
    page.goto("/")
    page.locator("#own-file summary").click()
    with page.expect_download() as d:
        page.get_by_role("link", name="L058_0007.dcm").click()
    path = tmp_path / d.value.suggested_filename
    d.value.save_as(path)
    page.set_input_files("#file", path)
    expect(page.locator("#angle-box")).to_be_hidden()
    page.get_by_role("button", name="Chạy thử").click()
    wait_done(page)
    assert loaded_images(page) == 18 and page.locator("[data-metric=ssim]").count() == 6
    expect(page.get_by_text("Bệnh nhân này mô hình chưa từng học.")).to_be_visible()


def test_e03_upload_npy(page: Page, tmp_path):
    src = (KLTN / "demo/samples/upload_examples/L058_00000022_120.npy").read_bytes()
    plain, hinted = tmp_path / "sino.npy", tmp_path / "x_90.npy"
    plain.write_bytes(src)
    hinted.write_bytes(src)
    page.goto("/")
    page.locator("#own-file summary").click()
    page.set_input_files("#file", hinted)
    expect(page.locator("input[name=npy_angle][value='90']")).to_be_checked()
    page.set_input_files("#file", plain)
    run = page.locator("#run")
    expect(run).to_be_disabled()                      # chưa chọn góc thì chưa chạy được
    page.locator(".chip", has_text="120°").click()
    run.click()
    wait_done(page)
    assert loaded_images(page) == 5
    expect(page.get_by_text("Không có ảnh gốc nên không tính được PSNR, SSIM, RMSE.")).to_be_visible()
    assert page.locator("[data-metric=psnr]").count() == 0


@pytest.mark.parametrize("size", SIZES)
def test_e04_raw_projection_message(page: Page, tmp_path, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    raw = tmp_path / "proj.dcm"
    raw.write_bytes(fake_dicom(SOPClassUID="1.2.840.10008.5.1.4.1.1.66"))
    page.goto("/")
    page.locator("#own-file summary").click()
    page.set_input_files("#file", raw)
    page.locator("#run").click()
    alert = page.locator("#form-error")
    expect(alert).to_contain_text("dữ liệu chiếu thô")
    shoot(page, "raw-error")
    alert.get_by_role("link").click()
    expect(page.get_by_role("heading", name="Hướng dẫn lấy dữ liệu")).to_be_visible()


def test_e05_official_links(page: Page):
    page.goto("/")
    page.locator("#own-file summary").click()
    link = page.get_by_role("link", name="Mở trang tải của AAPM")
    expect(link).to_have_attribute("href", BOX)
    expect(link).to_have_attribute("target", "_blank")
    expect(link).to_have_attribute("rel", "noopener")
    page.context.route("https://aapm.app.box.com/**", lambda r: r.fulfill(body="box"))
    with page.expect_popup() as popup:
        link.click()
    assert BOX.match(popup.value.url) and page.locator("#own-file").get_attribute("open") is not None


def test_e07_e08_history(page: Page):
    first = run_sample(page, "L064_0091")
    before = page.locator("[data-metric=psnr]").all_inner_texts()
    second = run_sample(page, "L094_0082")
    page.goto("/history")
    links = [a.get_attribute("href") for a in page.locator(".card-link").all()]
    assert [first.endswith(links[1]), second.endswith(links[0])] == [True, True]
    shoot(page, "history")
    page.locator(".card-link").nth(1).click()
    page.wait_for_url(first)
    page.reload()
    expect(page.locator("#status")).to_be_hidden()
    assert page.locator("[data-metric=psnr]").all_inner_texts() == before
    page.goto("/history")
    assert page.locator(".card").count() == 2                 # mở lại không tạo run mới
    # E-08: xóa có hỏi xác nhận
    page.locator(".delete").nth(1).click()
    expect(page.locator("#confirm")).to_be_visible()
    page.locator("#confirm-no").click()
    assert page.locator(".card").count() == 2
    page.locator(".delete").nth(1).click()
    page.locator("#confirm-yes").click()
    expect(page.locator(".card")).to_have_count(1)
    assert page.goto(first).status == 404
    expect(page.get_by_text("Không tìm thấy nội dung này")).to_be_visible()


LAYOUT_JS = """() => {
  const doc = document.documentElement, bad = [];
  if (doc.scrollWidth > doc.clientWidth) bad.push(`cuộn ngang ${doc.scrollWidth} > ${doc.clientWidth}`);
  const shown = (e) => e.checkVisibility() && !e.closest('.sr-only, .skip');
  for (const e of document.querySelectorAll('h1,h2,h3,p,li,td,th,figcaption,.btn,.tile-name,label,summary,#picked')) {
    if (shown(e) && e.id !== 'picked' && e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'inline')
      bad.push('chữ bị cắt: ' + e.textContent.trim().slice(0, 40));
  }
  for (const e of document.querySelectorAll('a,button,select,summary,.tile,.chip')) {
    if (!shown(e) || getComputedStyle(e).display === 'inline') continue;   // link nằm trong câu văn được miễn
    const r = e.getBoundingClientRect();
    if (r.height < 43.5 || r.width < 43.5) bad.push(`vùng bấm ${r.width.toFixed(0)}x${r.height.toFixed(0)}: ` + e.textContent.trim().slice(0, 30));
  }
  return bad;
}"""


@pytest.mark.parametrize("size", SIZES)
def test_e09_layout(page: Page, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    run_url = run_sample(page)
    for path in ("/", run_url, "/history", "/guide", "/runs/khong-co"):
        page.goto(path)
        page.wait_for_load_state("networkidle")
        for d in page.locator("details").all():
            d.locator("summary").click()
        assert page.evaluate(LAYOUT_JS) == [], path
    shoot(page, "layout")


def test_e10_viewer_keyboard_and_touch(browser, base_url):
    ctx = browser.new_context(base_url=base_url, viewport={"width": 390, "height": 844}, has_touch=True)
    page = ctx.new_page()
    run_sample(page)
    page.locator(".shot[data-slot='120_fbp']").tap()
    title = page.locator("#viewer-title")
    expect(title).to_contain_text("FBP")
    page.keyboard.press("ArrowRight")
    expect(title).to_contain_text("LEARN")
    page.locator("#viewer-next").tap()
    expect(title).to_contain_text("SOLAR v2-F")
    page.locator("#viewer-next").tap()
    expect(title).to_contain_text("Ảnh gốc")                  # quay vòng về đầu nhóm
    page.locator("#viewer-zoom").tap()
    stage = page.locator("#viewer-stage")
    pos = stage.evaluate("e => { e.scrollTo(200, 100); return [e.scrollLeft, e.scrollTop]; }")
    page.locator("#viewer-next").tap()
    assert stage.evaluate("e => [e.scrollLeft, e.scrollTop]") == pos and pos[0] > 0
    page.keyboard.press("Escape")
    expect(page.locator("#viewer")).to_be_hidden()
    ctx.close()


def test_e11_offline_then_back(page: Page):
    """Mất mạng khi đang chờ rồi có lại: tự cập nhật tiếp."""
    page.goto("/")
    page.locator("input[value='L107_0168']").check()
    page.locator("#run").click()
    page.wait_for_url("**/runs/*", wait_until="commit")
    page.context.set_offline(True)
    expect(page.locator("#status-text")).to_contain_text("Mất kết nối", timeout=15_000)
    page.context.set_offline(False)
    expect(page.locator("#status")).to_be_hidden(timeout=60_000)
    assert loaded_images(page) == 18


@pytest.mark.skipif(not AXE, reason="Cần AXE_JS=<axe.min.js>")
def test_e12_accessibility(page: Page):
    run_url = run_sample(page)
    for path in ("/", run_url, "/history", "/guide"):
        page.goto(path)
        page.wait_for_load_state("networkidle")
        for d in page.locator("details").all():
            d.locator("summary").click()
        page.add_script_tag(path=AXE)
        res = page.evaluate("async () => (await axe.run()).violations.map(v => [v.impact, v.id, v.nodes.slice(0, 3).map(n => n.html.slice(0, 120))])")
        serious = [v for v in res if v[0] in ("serious", "critical")]
        assert not serious, (path, serious)
        assert page.locator("img:not([alt])").count() == 0


def test_e13_random(page: Page):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto("/")
    seen = set()
    for _ in range(5):
        page.locator("#random").click()
        page.wait_for_timeout(700)
        tile = page.locator(".tile:has(input:checked)")
        expect(tile).to_be_in_viewport(ratio=0.9)
        expect(page.locator("#picked")).to_have_text(tile.inner_text().strip())
        seen.add(tile.inner_text())
        expect(page.locator("#run")).to_be_enabled()
        page.evaluate("scrollTo({top: 0, behavior: 'instant'})")
    assert len(seen) >= 4


def test_e14_first_load_is_light(page: Page):
    sizes = []
    page.on("requestfinished", lambda r: sizes.append(sum(r.sizes()[k] for k in ("responseBodySize", "responseHeadersSize"))))
    page.goto("/")
    page.wait_for_load_state("networkidle")
    assert len(sizes) < 10 and sum(sizes) < 1_000_000, (len(sizes), sum(sizes))
    # Ô thứ i trong lưới phải trỏ đúng ô thứ i của ảnh ghép
    items = page.request.get("/api/samples").json()["items"]
    for x in (items[0], items[37], items[99]):
        pos = page.locator(f"input[value='{x['sample_id']}'] + .thumb").evaluate("e => e.style.backgroundPosition")
        got = [float(v.rstrip("%")) for v in pos.split()]
        assert got == pytest.approx([x["index"] % 10 / 9 * 100, x["index"] // 10 / 9 * 100], abs=0.01)


def test_sprite_tiles_match_dicom():
    """Từng ô của thumbs.webp đúng là lát có mã tương ứng (so tương quan với ảnh DICOM)."""
    import csv

    import numpy as np
    from PIL import Image
    import pydicom

    sprite = np.asarray(Image.open(WEBAPP / "samples/thumbs.webp").convert("L"), float)
    with open(WEBAPP / "samples/manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    small = []
    for r in rows:
        ds = pydicom.dcmread(WEBAPP / "samples/dicom" / r["file"])
        hu = np.clip(ds.pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept), -160, 240)
        small.append(hu.reshape(128, 4, 128, 4).mean((1, 3)).ravel())
    tiles = [sprite[i // 10 * 128:][:128, i % 10 * 128:][:, :128].ravel() for i in range(100)]
    corr = np.corrcoef(np.array(tiles), np.array(small))[:100, 100:]
    assert (corr.argmax(1) == np.arange(100)).all()


def test_csp_has_no_violation(browser, base_url):
    """Chạy trọn luồng chính với CSP thật: không có gì bị trình duyệt chặn, không lỗi JavaScript."""
    ctx = browser.new_context(base_url=base_url)
    page, problems = ctx.new_page(), []
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: problems.append(str(e)))
    url = run_sample(page)
    for path in ("/", url, "/history", "/guide"):
        page.goto(path)
        page.wait_for_load_state("networkidle")
    assert not problems
    ctx.close()


def test_html_filename_is_text(page: Page, tmp_path):
    """Tên tệp chứa thẻ HTML hiện dưới dạng chữ ở mọi nơi."""
    if os.name == "nt":
        pytest.skip("Windows không cho đặt tên tệp có dấu < >")
    path = tmp_path / "<img src=x onerror=document.title='XSS'>.dcm"
    path.write_bytes(Path(DICOM).read_bytes())
    page.goto("/")
    page.locator("#own-file summary").click()
    page.set_input_files("#file", path)
    page.locator("#run").click()
    wait_done(page)
    assert "<img" in page.locator("h1").inner_text()
    page.goto("/history")
    page.locator(".delete").first.click()
    assert "<img" in page.locator("#confirm-name").inner_text() and page.title() != "XSS"
