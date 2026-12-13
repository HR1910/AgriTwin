import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_presentation():
    prs = Presentation()
    
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    
    # Color Palette
    DARK_SLATE = RGBColor(15, 23, 42)
    EMERALD_DARK = RGBColor(6, 78, 59)
    EMERALD_PRIMARY = RGBColor(5, 150, 105)
    MINT_LIGHT = RGBColor(209, 250, 229)
    SKY_BLUE = RGBColor(2, 132, 199)
    ICE_BLUE = RGBColor(224, 242, 254)
    BG_LIGHT = RGBColor(248, 250, 252)
    CARD_BORDER = RGBColor(226, 232, 240)
    TEXT_MAIN = RGBColor(30, 41, 59)
    TEXT_MUTED = RGBColor(71, 85, 105)
    WHITE = RGBColor(255, 255, 255)
    
    blank_layout = prs.slide_layouts[6]

    def set_slide_bg(slide, color):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_header(slide, title, category="PROGRESS REPORT"):
        top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.1))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = EMERALD_PRIMARY
        top_bar.line.fill.background()
        
        pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.35), Inches(2.2), Inches(0.35))
        pill.fill.solid()
        pill.fill.fore_color.rgb = MINT_LIGHT
        pill.line.color.rgb = EMERALD_PRIMARY
        tf_pill = pill.text_frame
        tf_pill.text = category
        p_pill = tf_pill.paragraphs[0]
        p_pill.font.size = Pt(11)
        p_pill.font.bold = True
        p_pill.font.color.rgb = EMERALD_DARK
        p_pill.alignment = PP_ALIGN.CENTER
        
        tx_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.8))
        tf = tx_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = EMERALD_DARK

    def add_card(slide, left, top, width, height, bg_color=BG_LIGHT, border_color=CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        if border_color:
            card.line.color.rgb = border_color
            card.line.width = Pt(1)
        else:
            card.line.fill.background()
        return card

    # SLIDE 1: Title Slide
    slide1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide1, DARK_SLATE)
    
    top_accent = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.15))
    top_accent.fill.solid()
    top_accent.fill.fore_color.rgb = EMERALD_PRIMARY
    top_accent.line.fill.background()
    
    title_box = slide1.shapes.add_textbox(Inches(1.0), Inches(0.8), Inches(11.333), Inches(2.2))
    tf1 = title_box.text_frame
    tf1.word_wrap = True
    
    p0 = tf1.paragraphs[0]
    p0.text = "AMITY SCHOOL OF ENGINEERING & TECHNOLOGY"
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = SKY_BLUE
    
    p1 = tf1.add_paragraph()
    p1.text = "Multi-Agent Intelligent System for Smart and Sustainable Agriculture"
    p1.font.size = Pt(32)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_before = Pt(10)
    
    p2 = tf1.add_paragraph()
    p2.text = "Minor Project Progress Report | Group No: 46 | Area: Agentic AI | Session: 2026–27"
    p2.font.size = Pt(16)
    p2.font.color.rgb = MINT_LIGHT
    p2.space_before = Pt(10)
    
    card_team = add_card(slide1, Inches(1.0), Inches(3.4), Inches(5.4), Inches(3.2), bg_color=RGBColor(30, 41, 59), border_color=EMERALD_PRIMARY)
    tf_team = card_team.text_frame
    tf_team.word_wrap = True
    
    pt0 = tf_team.paragraphs[0]
    pt0.text = "PROJECT TEAM DETAILS"
    pt0.font.size = Pt(16)
    pt0.font.bold = True
    pt0.font.color.rgb = EMERALD_PRIMARY
    
    pt1 = tf_team.add_paragraph()
    pt1.text = "• Leisha Jain\n  Enrollment No: A023116123003\n  Prog: B.Tech (CSE) - MBA"
    pt1.font.size = Pt(14)
    pt1.font.color.rgb = WHITE
    pt1.space_before = Pt(10)
    
    pt2 = tf_team.add_paragraph()
    pt2.text = "• Harshit Rai\n  Enrollment No: A2305223229\n  Prog: B.Tech (CSE)"
    pt2.font.size = Pt(14)
    pt2.font.color.rgb = WHITE
    pt2.space_before = Pt(10)

    card_guide = add_card(slide1, Inches(6.9), Inches(3.4), Inches(5.4), Inches(3.2), bg_color=RGBColor(30, 41, 59), border_color=SKY_BLUE)
    tf_guide = card_guide.text_frame
    tf_guide.word_wrap = True
    
    pg0 = tf_guide.paragraphs[0]
    pg0.text = "FACULTY GUIDE & INSTITUTION"
    pg0.font.size = Pt(16)
    pg0.font.bold = True
    pg0.font.color.rgb = SKY_BLUE
    
    pg1 = tf_guide.add_paragraph()
    pg1.text = "Project Guide:\n(Prof) Dr. Seema Sharma\nAssociate Professor"
    pg1.font.size = Pt(15)
    pg1.font.color.rgb = WHITE
    pg1.space_before = Pt(12)
    
    pg2 = tf_guide.add_paragraph()
    pg2.text = "Institution:\nAmity University Uttar Pradesh, Noida Campus\nSector 125, Noida, UP - 201007"
    pg2.font.size = Pt(14)
    pg2.font.color.rgb = TEXT_MUTED
    pg2.space_before = Pt(14)

    # SLIDE 2: Project Motivation & Problem Statement
    slide2 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide2, WHITE)
    add_header(slide2, "Project Motivation & Problem Statement")
    
    card1 = add_card(slide2, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), ICE_BLUE, SKY_BLUE)
    tf_c1 = card1.text_frame
    tf_c1.word_wrap = True
    p = tf_c1.paragraphs[0]
    p.text = "The Reality of Precision Farming"
    p.font.size = Pt(20); p.font.bold = True; p.font.color.rgb = SKY_BLUE
    
    items1 = [
        "IoT Sensor Network Growth: Modern farms deploy vast arrays of moisture, pH, NPK, and temperature sensors.",
        "Automation Dependency: Automated irrigation, fertigation, and pest spraying rely strictly on real-time sensor streams.",
        "Operational Silos: Traditional automation lacks dynamic context-awareness across different farming tasks."
    ]
    for item in items1:
        p = tf_c1.add_paragraph()
        p.text = "• " + item
        p.font.size = Pt(14); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(14)

    card2 = add_card(slide2, Inches(6.8), Inches(1.6), Inches(5.6), Inches(5.2), MINT_LIGHT, EMERALD_PRIMARY)
    tf_c2 = card2.text_frame
    tf_c2.word_wrap = True
    p = tf_c2.paragraphs[0]
    p.text = "The Unaddressed Reliability Gap"
    p.font.size = Pt(20); p.font.bold = True; p.font.color.rgb = EMERALD_DARK
    
    items2 = [
        "Flawed Sensor Assumption: Prior Multi-Agent Systems assume sensor telemetry is 100% clean and trustworthy.",
        "Physical Failures: Field hardware suffers drift, Gaussian noise, stuck values, and packet dropouts.",
        "Destructive Decisions: Unchecked faulty data leads to severe over-irrigation, fertilizer runoff, or missed pest alerts.",
        "Core Objective: Establish a Trust-Aware MAS that filters out corrupted IoT data before taking farm actions."
    ]
    for item in items2:
        p = tf_c2.add_paragraph()
        p.text = "• " + item
        p.font.size = Pt(14); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(12)

    # SLIDE 3: Objectives & Scope
    slide3 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide3, WHITE)
    add_header(slide3, "Project Objectives & Scope")
    
    objs = [
        ("01", "Multi-Agent System Architecture", "Design a collaborative Multi-Agent System (MAS) architecture tailored for synchronized farm management (irrigation, nutrients, crop health).", EMERALD_PRIMARY),
        ("02", "Beta Trust Management Module", "Develop a continuous mathematical trust-scoring layer (Beta distribution) to evaluate sensor reliability and down-weight corrupted inputs.", SKY_BLUE),
        ("03", "Tree-Based Explainable AI", "Implement a proof-of-concept using Random Forest / XGBoost models integrated with SHAP for transparent, human-auditable advisories.", EMERALD_PRIMARY),
        ("04", "Fault-Injection Validation", "Systematically validate system resilience through controlled fault-injection experiments simulating real-world sensor degradation.", SKY_BLUE)
    ]
    
    for i, (num, title, desc, color) in enumerate(objs):
        x = Inches(0.8 + (i % 2) * 6.0)
        y = Inches(1.6 + (i // 2) * 2.6)
        card = add_card(slide3, x, y, Inches(5.6), Inches(2.3), BG_LIGHT, CARD_BORDER)
        tf = card.text_frame
        tf.word_wrap = True
        
        p0 = tf.paragraphs[0]
        p0.text = f"{num}. {title}"
        p0.font.size = Pt(18); p0.font.bold = True; p0.font.color.rgb = color
        
        p1 = tf.add_paragraph()
        p1.text = desc
        p1.font.size = Pt(14); p1.font.color.rgb = TEXT_MAIN; p1.space_before = Pt(8)

    # SLIDE 4: Literature Review - MAS
    slide4 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide4, WHITE)
    add_header(slide4, "Literature Review — Foundations of Agentic AI & MAS")
    
    c_left = add_card(slide4, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2))
    tf_l = c_left.text_frame; tf_l.word_wrap = True
    p = tf_l.paragraphs[0]; p.text = "Perception & Distributed Agentic AI"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = EMERALD_DARK
    
    lit1 = [
        "Srinivasu et al. (2026): Proposed a federated agentic framework combining DenseNet121, MobileNetV2, YOLOv8, and EfficientDet-D0. Achieved 96.4% global accuracy for disease classification and 0.978 mAP@0.5 for weed detection.",
        "Rao et al. (2026): Developed an autonomous decision support pipeline utilizing CNN, Random Forest, XGBoost, SHAP, and LIME for crop/soil recommendation.",
        "Chinnasamy et al. (2026): Designed an MPOMDP-based autonomous perception-reasoning-action loop for smart IoT farming."
    ]
    for item in lit1:
        p = tf_l.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(10)

    c_right = add_card(slide4, Inches(6.8), Inches(1.6), Inches(5.6), Inches(5.2))
    tf_r = c_right.text_frame; tf_r.word_wrap = True
    p = tf_r.paragraphs[0]; p.text = "Specialized Multi-Agent Applications"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = SKY_BLUE
    
    lit2 = [
        "Patel et al. / AgroNova (2026): Validated a hybrid edge-cloud autonomous greenhouse climate control platform using rule-based agents and Mistral-7B LLM over 7 months.",
        "Lee et al. (2025): Created an enhanced multi-agent drone swarm coordination algorithm using PPO/DQN for durian orchard patrolling.",
        "Verma et al. (2026): Applied RL multi-agent coordination with remote sensing (Sentinel/NDVI) for rice and sugarcane irrigation."
    ]
    for item in lit2:
        p = tf_r.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(10)

    # SLIDE 5: Literature Review - Trust & Gaps
    slide5 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide5, WHITE)
    add_header(slide5, "Literature Review — Sensor Trust & Identified Gaps")
    
    c_top = add_card(slide5, Inches(0.8), Inches(1.6), Inches(11.6), Inches(2.2), ICE_BLUE, SKY_BLUE)
    tf_t = c_top.text_frame; tf_t.word_wrap = True
    p = tf_t.paragraphs[0]; p.text = "Trust Modeling & Explainability in Precision Agriculture"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = SKY_BLUE
    
    items_t = [
        "Cybersecure Trust Architecture (Zenodo, 2026): Combined Beta-distribution trust scoring with SHAP and CNN-LSTM to evaluate sensor integrity, but lacked multi-agent negotiation.",
        "Federated XAI (Tahir et al., 2025): Explored privacy-preserving, transparent AI across distributed farms without continuous sensor reliability verification."
    ]
    for item in items_t:
        p = tf_t.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(6)

    c_gap = add_card(slide5, Inches(0.8), Inches(4.0), Inches(11.6), Inches(2.8), MINT_LIGHT, EMERALD_PRIMARY)
    tf_g = c_gap.text_frame; tf_g.word_wrap = True
    p = tf_g.paragraphs[0]; p.text = "IDENTIFIED RESEARCH GAP & OUR PROPOSED SOLUTION"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = EMERALD_DARK
    
    items_g = [
        "The Fundamental Research Gap: Prior studies either focus on multi-agent execution assuming 100% clean data OR model sensor trust without multi-agent collaborative inference.",
        "Our Novel Synthesis: We integrate Beta-distribution continuous sensor trust scoring, multi-agent RF/XGBoost collaborative reasoning, SHAP transparency, and fault-injection verification into a single unified architecture."
    ]
    for item in items_g:
        p = tf_g.add_paragraph(); p.text = "• " + item; p.font.size = Pt(14); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(8)

    # SLIDE 6: Comparative Analysis Table 1
    slide6 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide6, WHITE)
    add_header(slide6, "State-of-the-Art Comparative Analysis (1/2)")
    
    rows, cols = 6, 4
    left, top, width, height = Inches(0.8), Inches(1.6), Inches(11.733), Inches(5.2)
    table_shape = slide6.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table
    table.columns[0].width = Inches(2.4)
    table.columns[1].width = Inches(3.1)
    table.columns[2].width = Inches(3.1)
    table.columns[3].width = Inches(3.133)
    
    headers = ["Study (Year)", "Key Approach", "Advantages", "Limitations"]
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.fill.solid(); cell.fill.fore_color.rgb = EMERALD_DARK
        p = cell.text_frame.paragraphs[0]; p.text = h
        p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = WHITE
        
    data1 = [
        ("Srinivasu et al. (2026)", "Federated Multi-Agent (DenseNet121, YOLOv8)", "96.4% Accuracy; privacy-preserving FL", "No sensor trust/fault handling; static data"),
        ("Rao et al. (2026)", "Sequential MAS pipeline + RF/XGBoost + SHAP", "High interpretability for crop advisory", "Lacks real-field validation & adaptability"),
        ("Chinnasamy et al. (2026)", "MPOMDP-based IoT perception-action loop", "Formal decision-theoretic lifecycle", "Conceptual proof-of-concept; no real deployment"),
        ("Zenodo (2026)", "Beta Trust Model + CNN-LSTM + SHAP", "Directly models sensor trust & security", "Missing multi-agent coordination layer"),
        ("Tahir et al. (2025)", "Federated Learning + SHAP/LIME/Grad-CAM", "Transparent, privacy-preserving", "No autonomous multi-agent execution")
    ]
    
    for row_idx, row_data in enumerate(data1, start=1):
        for col_idx, text in enumerate(row_data):
            cell = table.cell(row_idx, col_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BG_LIGHT if row_idx % 2 == 1 else WHITE
            p = cell.text_frame.paragraphs[0]; p.text = text
            p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN

    # SLIDE 7: Comparative Analysis Table 2
    slide7 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide7, WHITE)
    add_header(slide7, "State-of-the-Art Comparative Analysis (2/2)")
    
    table_shape2 = slide7.shapes.add_table(rows, cols, left, top, width, height)
    table2 = table_shape2.table
    table2.columns[0].width = Inches(2.4)
    table2.columns[1].width = Inches(3.1)
    table2.columns[2].width = Inches(3.1)
    table2.columns[3].width = Inches(3.133)
    
    for i, h in enumerate(headers):
        cell = table2.cell(0, i)
        cell.fill.solid(); cell.fill.fore_color.rgb = EMERALD_DARK
        p = cell.text_frame.paragraphs[0]; p.text = h
        p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = WHITE
        
    data2 = [
        ("Patel et al. (2026)", "Edge-Cloud Rule Agents + Mistral-7B LLM", "7-month real greenhouse deployment", "Heavy LLM dependency; no trust testing"),
        ("Krishnan et al. (2026)", "MA-XAI: 5-Agent causal pipeline + XAI", "System-level XAI with causal discovery", "No IoT sensor trust evaluation"),
        ("Verma et al. (2026)", "Decentralized RL + Remote Sensing (NDVI)", "Field-tested on rice & sugarcane", "Limited agent coordination depth"),
        ("Lee et al. (2025)", "Multi-Agent Drone Swarm Patrol (PPO/DQN)", "Effective swarm coordination", "Simulation-only; ignores comms failure"),
        ("PROPOSED WORK", "Trust-Aware MAS + RF/XGBoost + SHAP", "Unified trust filtering, MAS consensus & XAI", "Requires edge deployment scaling")
    ]
    
    for row_idx, row_data in enumerate(data2, start=1):
        for col_idx, text in enumerate(row_data):
            cell = table2.cell(row_idx, col_idx)
            cell.fill.solid()
            if row_idx == 5:
                cell.fill.fore_color.rgb = MINT_LIGHT
            else:
                cell.fill.fore_color.rgb = BG_LIGHT if row_idx % 2 == 1 else WHITE
            p = cell.text_frame.paragraphs[0]; p.text = text
            p.font.size = Pt(11); p.font.bold = (row_idx == 5); p.font.color.rgb = EMERALD_DARK if row_idx == 5 else TEXT_MAIN

    # SLIDE 8: Architecture
    slide8 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide8, WHITE)
    add_header(slide8, "Proposed System Architecture")
    
    layers = [
        ("LAYER 1: PERCEPTION & IOT ACQUISITION", "Captures raw environmental telemetry: Soil Moisture, NPK, pH, Temperature, Humidity, stamped with Sensor ID & Timestamp.", SKY_BLUE),
        ("LAYER 2: BETA TRUST MANAGEMENT (CORE NOVELTY)", "Evaluates dynamic sensor reliability continuously. Down-weights noisy/failing readings using Beta(α, β) distribution prior to inference.", EMERALD_PRIMARY),
        ("LAYER 3: MULTI-AGENT DECISION & CONSENSUS", "Specialized Agents (Irrigation, Nutrient, Crop Health) run RF/XGBoost. Coordination Agent resolves conflicts via trust-weighted voting.", SKY_BLUE),
        ("LAYER 4: EXPLAINABILITY & FAULT VALIDATION", "Computes SHAP feature attribution for human transparency. Validates system stability under fault-injection scenarios.", EMERALD_PRIMARY)
    ]
    
    for i, (title, desc, color) in enumerate(layers):
        y = Inches(1.6 + i * 1.3)
        card = add_card(slide8, Inches(0.8), y, Inches(11.733), Inches(1.1), BG_LIGHT, color)
        tf = card.text_frame; tf.word_wrap = True
        
        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.size = Pt(15); p0.font.bold = True; p0.font.color.rgb = color
        
        p1 = tf.add_paragraph()
        p1.text = desc
        p1.font.size = Pt(13); p1.font.color.rgb = TEXT_MAIN; p1.space_before = Pt(4)

    # SLIDE 9: Trust Model & Decision Logic
    slide9 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide9, WHITE)
    add_header(slide9, "Mathematical Trust Model & Decision Logic")
    
    c_m1 = add_card(slide9, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), MINT_LIGHT, EMERALD_PRIMARY)
    tf_m1 = c_m1.text_frame; tf_m1.word_wrap = True
    p = tf_m1.paragraphs[0]; p.text = "Beta Distribution Trust Formulation"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = EMERALD_DARK
    
    m1_items = [
        "Neutral Initial Prior: α = 1, β = 1 (Uniform Distribution)",
        "Expected Trust Value Equation:\n  E[Trust] = α / (α + β)",
        "Evidence Update Rule:\n  • Consistent Reading: α ← α + 1\n  • Anomalous/Faulty Reading: β ← β + 1",
        "Trust Score Bounds: T_s ∈ [0, 1]. Readings from sensors with T_s < 0.5 are automatically flagged and isolated."
    ]
    for item in m1_items:
        p = tf_m1.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(10)

    c_m2 = add_card(slide9, Inches(6.8), Inches(1.6), Inches(5.6), Inches(5.2), ICE_BLUE, SKY_BLUE)
    tf_m2 = c_m2.text_frame; tf_m2.word_wrap = True
    p = tf_m2.paragraphs[0]; p.text = "Trust-Weighted Agent Execution"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = SKY_BLUE
    
    m2_items = [
        "Feature Scaling by Trust:\n  x̂_i = x_i · T_s(i)",
        "Specialized Inference: RF / XGBoost agents execute on trust-scaled feature vectors x̂_i.",
        "Consensus Negotiation: Coordination Agent weights recommendation votes by path reliability.",
        "SHAP Interpretability: SHAP values calculated over trust-weighted features reveal exact diagnostic drivers."
    ]
    for item in m2_items:
        p = tf_m2.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(10)

    # SLIDE 10: Fault-Injection Framework
    slide10 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide10, WHITE)
    add_header(slide10, "Fault-Injection Experimental Framework")
    
    faults = [
        ("SENSOR DRIFT", "x_t = x_t + δ · t\nSimulates calibration loss over time.", SKY_BLUE),
        ("NOISE SPIKES", "x_t = x_t + N(0, σ²)\nSimulates electrical & environmental noise.", EMERALD_PRIMARY),
        ("DATA DROPOUTS", "x_t = NaN / 0\nSimulates packet drops & wireless signal loss.", SKY_BLUE),
        ("STUCK-AT FAULTS", "x_t = C (Constant)\nSimulates hardware failure & frozen probes.", EMERALD_PRIMARY)
    ]
    
    for i, (title, desc, color) in enumerate(faults):
        x = Inches(0.8 + (i % 2) * 6.0)
        y = Inches(1.6 + (i // 2) * 2.6)
        card = add_card(slide10, x, y, Inches(5.6), Inches(2.3), BG_LIGHT, color)
        tf = card.text_frame; tf.word_wrap = True
        
        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.size = Pt(16); p0.font.bold = True; p0.font.color.rgb = color
        
        p1 = tf.add_paragraph()
        p1.text = desc
        p1.font.size = Pt(14); p1.font.color.rgb = TEXT_MAIN; p1.space_before = Pt(8)

    # SLIDE 11: Data Collection & Progress
    slide11 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide11, WHITE)
    add_header(slide11, "Data Collection & Work Progress Summary")
    
    c_p1 = add_card(slide11, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2))
    tf_p1 = c_p1.text_frame; tf_p1.word_wrap = True
    p = tf_p1.paragraphs[0]; p.text = "Work Completed to Date"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = EMERALD_DARK
    
    p1_items = [
        "Finalized project title, defined core objectives, assigned team responsibilities.",
        "Completed comprehensive literature survey across Agentic AI, MAS, XAI, and Trust models.",
        "Defined complete system requirements and 4-layer architectural scope."
    ]
    for item in p1_items:
        p = tf_p1.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(12)

    c_p2 = add_card(slide11, Inches(6.8), Inches(1.6), Inches(5.6), Inches(5.2))
    tf_p2 = c_p2.text_frame; tf_p2.word_wrap = True
    p = tf_p2.paragraphs[0]; p.text = "Multi-State Agricultural Data Repository"; p.font.size = Pt(18); p.font.bold = True; p.font.color.rgb = SKY_BLUE
    
    p2_items = [
        "Punjab, MP & UP: District-level irrigated area, market infrastructure, crop pricing, rainfall, crop yield & moisture data.",
        "Punjab, MH & UP: Soil profiles, NPK nutrient levels, and ICRISAT soil taxonomy.",
        "Maharashtra (5 Districts): Dedicated crop-fertilizer and micro-nutrient observations."
    ]
    for item in p2_items:
        p = tf_p2.add_paragraph(); p.text = "• " + item; p.font.size = Pt(13); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(12)

    # SLIDE 12: Project Schedule & PERT
    slide12 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide12, WHITE)
    add_header(slide12, "Project Schedule & PERT Task Matrix")
    
    rows, cols = 7, 6
    left, top, width, height = Inches(0.8), Inches(1.6), Inches(11.733), Inches(5.2)
    t_shape = slide12.shapes.add_table(rows, cols, left, top, width, height)
    t = t_shape.table
    t.columns[0].width = Inches(5.733)
    for c in range(1, 6):
        t.columns[c].width = Inches(1.2)
        
    pert_headers = ["Task Description", "W1", "W2", "W3", "W4", "W5"]
    for idx, h in enumerate(pert_headers):
        cell = t.cell(0, idx)
        cell.fill.solid(); cell.fill.fore_color.rgb = EMERALD_DARK
        p = cell.text_frame.paragraphs[0]; p.text = h
        p.font.size = Pt(13); p.font.bold = True; p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if idx > 0 else PP_ALIGN.LEFT

    pert_data = [
        ("Project Finalization & Objective Definition", "✓", "", "", "", ""),
        ("Literature Review & Gap Analysis", "", "✓", "✓", "", ""),
        ("Requirement & Scope Definition", "", "", "✓", "", ""),
        ("Economic & Market Data Collection", "", "", "", "✓", ""),
        ("Soil & Nutrient Data Collection", "", "", "", "✓", ""),
        ("Crop Yield & Moisture Data Aggregation", "", "", "", "", "✓")
    ]
    
    for r_idx, r_data in enumerate(pert_data, start=1):
        for c_idx, val in enumerate(r_data):
            cell = t.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = BG_LIGHT if r_idx % 2 == 1 else WHITE
            p = cell.text_frame.paragraphs[0]; p.text = val
            p.font.size = Pt(12); p.font.bold = (c_idx > 0); p.font.color.rgb = EMERALD_PRIMARY if val == "✓" else TEXT_MAIN
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT

    # SLIDE 13: References
    slide13 = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide13, WHITE)
    add_header(slide13, "Key Bibliographic References")
    
    c_ref = add_card(slide13, Inches(0.8), Inches(1.6), Inches(11.733), Inches(5.2))
    tf_ref = c_ref.text_frame; tf_ref.word_wrap = True
    
    refs = [
        "1. Srinivasu, P.N., Pavate, A., et al. (2026). Agentic AI for smart and sustainable precision agriculture. Frontiers in Plant Science, 16, 1706428.",
        "2. Swati, N.L.P., Gupta, S.V., et al. (2026). Agentic AI-driven autonomous decision support system for smart agriculture. Sci Rep 16, 9972.",
        "3. Murad, M., Ahmed, M., et al. (2026). Agentic AI Framework to Automate Traditional Farming for Smart Agriculture. AgriEngineering, 8(1), 8.",
        "4. Tariq Saeed & Dr. Muhammad Fahad (2026). A Cybersecure Trust-Aware Explainable AI Architecture for Sustainable Precision Agriculture. Zenodo, doi: 10.5281/zenodo.21587644.",
        "5. Tahir, H., Alayed, W., & Hassan, W.U. (2025). A Federated Explainable AI Framework for Smart Agriculture. IEEE Access, 13, 97567-97584.",
        "6. Nandan, A.R.S. (2026). MA-XAI: A Multi-Agent Explainable Artificial Intelligence Framework for Crop Yield Prediction and Agricultural Decision Support. SSRN."
    ]
    
    p0 = tf_ref.paragraphs[0]
    p0.text = refs[0]
    p0.font.size = Pt(11); p0.font.color.rgb = TEXT_MAIN
    
    for r in refs[1:]:
        p = tf_ref.add_paragraph()
        p.text = r
        p.font.size = Pt(11); p.font.color.rgb = TEXT_MAIN; p.space_before = Pt(8)

    # Save presentation
    output_path = "Multi_Agent_Smart_Agriculture_Progress_Report.pptx"
    prs.save(output_path)
    print(f"Successfully generated PowerPoint presentation: {output_path}")

if __name__ == "__main__":
    create_presentation()