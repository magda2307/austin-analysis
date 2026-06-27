import time
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
    print("Starting screenshots...")
    url = "http://localhost:8501"
    
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    latex_dir = Path("THESIS_LATEX_FINAL/reports/figures")
    latex_dir.mkdir(parents=True, exist_ok=True)
    
    with sync_playwright() as p:
        # Polish iOS default: iPhone 15 Pro, locale pl-PL, Warsaw timezone, Safari User Agent
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 393, "height": 852},
            is_mobile=True,
            has_touch=True,
            locale="pl-PL",
            timezone_id="Europe/Warsaw",
            user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1",
            device_scale_factor=3
        )
        page = context.new_page()
        
        print(f"Connecting to {url}...")
        page.goto(url, timeout=60000)
        page.wait_for_selector(".stApp", state="visible", timeout=60000)
        time.sleep(5)  # wait for re-rendering
        
        # 1. Open sidebar if collapsed (to change language)
        expand_btn = page.locator("[data-testid='stExpandSidebarButton']").first
        if expand_btn.is_visible():
            print("Expanding sidebar...")
            expand_btn.click()
            time.sleep(1.5)
            
        # 2. Select 'Polski' in language selectbox
        selectbox = page.locator("[data-testid='stSidebar'] [data-testid='stSelectbox']").first
        selectbox.wait_for(state="visible", timeout=10000)
        selectbox.click()
        time.sleep(1.5)
        
        option = page.locator("ul[role='listbox'] li[role='option'], div[role='listbox'] div[role='option'], li[role='option']").filter(has_text="Polski")
        option.wait_for(state="visible", timeout=5000)
        option.click()
        print("Selected language: Polski. Waiting for re-render...")
        time.sleep(5)
        
        # 3. Collapse sidebar back for clean screenshots
        collapse_btn = page.locator("[data-testid='stSidebarCollapseButton']").first
        if collapse_btn.is_visible():
            print("Collapsing sidebar...")
            collapse_btn.click()
            time.sleep(1.5)
            
        # Find tabs
        page.wait_for_selector("button[role='tab']", timeout=20000)
        tabs = page.locator("button[role='tab']")
        count = tabs.count()
        print(f"Found {count} tabs.")
        
        for idx in range(count):
            tab_element = tabs.nth(idx)
            tab_name = tab_element.inner_text().strip().replace(" ", "_").replace(":", "").replace("/", "_")
            print(f"\n--- Clicking Tab {idx}: {tab_name} ---")
            tab_element.click()
            
            # Wait for spinners and data rendering
            time.sleep(5)
            
            # Save the full page screenshot first
            full_path = output_dir / f"streamlit_ios_tab{idx}_full.png"
            page.screenshot(path=str(full_path), full_page=True)
            print(f"Saved full-page screenshot to {full_path}")
            
            # Also copy to latex dir
            latex_full_path = latex_dir / f"streamlit_ios_tab{idx}_full.png"
            page.screenshot(path=str(latex_full_path), full_page=True)
            print(f"Saved full-page screenshot to {latex_full_path}")
            
            # Scroll and capture screen-by-screen
            viewport_height = 852
            
            # Ensure container is scrollable and reset it to top first
            page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollTop = 0")
            time.sleep(1)
            
            current_scroll = 0
            screen_idx = 1
            while True:
                filename = f"streamlit_ios_tab{idx}_screen_{screen_idx}.png"
                filepath = output_dir / filename
                page.screenshot(path=str(filepath), full_page=False)
                print(f"Saved segment screenshot to {filename}")
                
                # Copy segment to latex dir
                latex_filepath = latex_dir / filename
                page.screenshot(path=str(latex_filepath), full_page=False)
                
                # Scroll down
                page.evaluate(f"document.querySelector('[data-testid=\"stMain\"]').scrollTop += {viewport_height}")
                time.sleep(2.0)  # Wait for rendering/lazy loading of plots
                
                new_scroll = page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollTop")
                print(f"Scrolled from {current_scroll} to {new_scroll}")
                
                if new_scroll <= current_scroll:
                    break
                current_scroll = new_scroll
                screen_idx += 1
                
        browser.close()
        print("\nAll screenshots completed successfully!")

if __name__ == "__main__":
    main()
