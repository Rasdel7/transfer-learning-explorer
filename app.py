import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Transfer Learning Explorer",
    page_icon="📉",
    layout="wide"
)

st.title("📉 Transfer Learning Explorer")
st.markdown("Visualize how pretrained models "
            "transfer knowledge — feature "
            "extraction vs fine-tuning, "
            "layer freezing and domain adaptation.")
st.markdown("---")

# ── Pretrained model architectures ───────────
MODELS = {
    "VGG16": {
        "params":    138_000_000,
        "top1_acc":  71.3,
        "top5_acc":  90.1,
        "year":      2014,
        "layers":    16,
        "input":     224,
        "color":     "#3498db",
        "strengths": ["Simple architecture",
                       "Good features",
                       "Well understood"],
        "weaknesses": ["Very large (528MB)",
                        "Slow inference",
                        "No skip connections"],
        "layer_groups": [
            ("Block1 Conv2D×2",   64, True),
            ("Block2 Conv2D×2",   128, True),
            ("Block3 Conv2D×3",   256, True),
            ("Block4 Conv2D×3",   512, True),
            ("Block5 Conv2D×3",   512, True),
            ("MaxPool + Flatten", 0, True),
            ("Dense 4096",        4096, False),
            ("Dense 4096",        4096, False),
            ("Dense 1000 Softmax",1000, False)
        ]
    },
    "ResNet50": {
        "params":    25_600_000,
        "top1_acc":  76.1,
        "top5_acc":  92.9,
        "year":      2015,
        "layers":    50,
        "input":     224,
        "color":     "#2ecc71",
        "strengths": ["Skip connections",
                       "Deep without vanishing grad",
                       "Efficient"],
        "weaknesses": ["Complex architecture",
                        "Many hyperparameters"],
        "layer_groups": [
            ("Conv1 7×7",          64, True),
            ("ResBlock ×3 (64)",   256, True),
            ("ResBlock ×4 (128)",  512, True),
            ("ResBlock ×6 (256)",  1024, True),
            ("ResBlock ×3 (512)",  2048, True),
            ("GlobalAvgPool",      2048, True),
            ("Dense 1000 Softmax", 1000, False)
        ]
    },
    "MobileNetV2": {
        "params":    3_400_000,
        "top1_acc":  71.8,
        "top5_acc":  91.0,
        "year":      2018,
        "layers":    53,
        "input":     224,
        "color":     "#e74c3c",
        "strengths": ["Tiny (14MB)",
                       "Fast inference",
                       "Mobile-friendly"],
        "weaknesses": ["Lower accuracy",
                        "Less robust to noise"],
        "layer_groups": [
            ("Conv 3×3",           32, True),
            ("InvertedRes ×2",     24, True),
            ("InvertedRes ×3",     32, True),
            ("InvertedRes ×4",     64, True),
            ("InvertedRes ×3",     96, True),
            ("InvertedRes ×3",     160, True),
            ("InvertedRes ×1",     320, True),
            ("Conv 1×1 + Pool",    1280, True),
            ("Dense 1000 Softmax", 1000, False)
        ]
    },
    "InceptionV3": {
        "params":    23_800_000,
        "top1_acc":  77.9,
        "top5_acc":  93.7,
        "year":      2015,
        "layers":    48,
        "input":     299,
        "color":     "#f39c12",
        "strengths": ["Efficient",
                       "Multi-scale features",
                       "High accuracy"],
        "weaknesses": ["Complex modules",
                        "299×299 input only"],
        "layer_groups": [
            ("Conv Stem",          192, True),
            ("Inception A ×3",     288, True),
            ("Inception B ×5",     768, True),
            ("Inception C ×2",     2048, True),
            ("GlobalAvgPool",      2048, True),
            ("Dense 1000 Softmax", 1000, False)
        ]
    },
    "EfficientNetB0": {
        "params":    5_300_000,
        "top1_acc":  77.1,
        "top5_acc":  93.3,
        "year":      2019,
        "layers":    237,
        "input":     224,
        "color":     "#9b59b6",
        "strengths": ["Best accuracy/params",
                       "Scalable",
                       "Compound scaling"],
        "weaknesses": ["Complex training",
                        "Sensitive to regularization"],
        "layer_groups": [
            ("Stem Conv",          32, True),
            ("MBConv1 ×1",         16, True),
            ("MBConv6 ×2",         24, True),
            ("MBConv6 ×2",         40, True),
            ("MBConv6 ×3",         80, True),
            ("MBConv6 ×3",         112, True),
            ("MBConv6 ×4",         192, True),
            ("MBConv6 ×1",         320, True),
            ("Head + Pool",        1280, True),
            ("Dense 1000 Softmax", 1000, False)
        ]
    }
}

TARGET_DATASETS = {
    "Medical Imaging (X-ray)": {
        "size":       5000,
        "classes":    2,
        "domain_gap": "High",
        "recommended": "ResNet50",
        "color":      "#e74c3c"
    },
    "Plant Disease Detection": {
        "size":       54000,
        "classes":    38,
        "domain_gap": "Medium",
        "recommended": "EfficientNetB0",
        "color":      "#2ecc71"
    },
    "Satellite Imagery": {
        "size":       27000,
        "classes":    10,
        "domain_gap": "High",
        "recommended": "ResNet50",
        "color":      "#3498db"
    },
    "Indian Food Classification": {
        "size":       10000,
        "classes":    80,
        "domain_gap": "Low",
        "recommended": "MobileNetV2",
        "color":      "#f39c12"
    },
    "Face Recognition": {
        "size":       500000,
        "classes":    1000,
        "domain_gap": "Low",
        "recommended": "VGG16",
        "color":      "#9b59b6"
    },
    "Custom (Small Dataset)": {
        "size":       500,
        "classes":    5,
        "domain_gap": "Unknown",
        "recommended": "MobileNetV2",
        "color":      "#95a5a6"
    }
}

def simulate_training(
    model_name, strategy,
    target_dataset, n_epochs=30,
    freeze_pct=0.8
):
    np.random.seed(42)

    dataset = TARGET_DATASETS[target_dataset]
    model   = MODELS[model_name]

    # Base accuracy depends on strategy + model
    base_acc = model['top1_acc'] / 100

    strategy_boost = {
        "Feature Extraction":  0.05,
        "Fine-tune Top Layers":0.10,
        "Fine-tune All Layers":0.08,
        "Train from Scratch":  -0.15
    }
    domain_penalty = {
        "Low": 0, "Medium": 0.05,
        "High": 0.12, "Unknown": 0.08
    }
    size_boost = min(0.1,
        np.log10(dataset['size']) * 0.02)

    target_acc = min(0.95, base_acc +
        strategy_boost.get(strategy, 0) -
        domain_penalty.get(
            dataset['domain_gap'], 0) +
        size_boost)

    # Training curves
    train_accs = []
    val_accs   = []
    train_losses = []
    val_losses   = []

    # Convergence speed by strategy
    conv_speed = {
        "Feature Extraction":  6,
        "Fine-tune Top Layers":4,
        "Fine-tune All Layers":3,
        "Train from Scratch":  2
    }.get(strategy, 4)

    for e in range(n_epochs):
        p = e / n_epochs
        t_acc = (0.3 + (target_acc - 0.3) *
                  (1 - np.exp(
                      -conv_speed * p)) +
                  np.random.normal(0, 0.01))
        v_acc = t_acc - 0.03 + \
                np.random.normal(0, 0.015)
        t_loss = 2.0 * np.exp(
            -conv_speed * p) + 0.1 + \
            np.random.normal(0, 0.02)
        v_loss = t_loss + 0.1 + \
                 np.random.normal(0, 0.02)

        train_accs.append(
            max(0.1, min(0.99, t_acc)))
        val_accs.append(
            max(0.08, min(0.97, v_acc)))
        train_losses.append(
            max(0.05, t_loss))
        val_losses.append(
            max(0.08, v_loss))

    return {
        'train_acc':   train_accs,
        'val_acc':     val_accs,
        'train_loss':  train_losses,
        'val_loss':    val_losses,
        'final_val':   val_accs[-1],
        'target_acc':  target_acc
    }

def get_frozen_params(model_name,
                       freeze_pct):
    model = MODELS[model_name]
    total = model['params']
    frozen = int(total * freeze_pct)
    trainable = total - frozen
    return frozen, trainable

# Session state
if 'tl_results' not in st.session_state:
    st.session_state.tl_results = None

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = \
    st.tabs([
        "🏗️ Model Explorer",
        "⚙️ Strategy Simulator",
        "🔒 Layer Freezing",
        "📊 Compare All",
        "🎯 Domain Adaptation",
        "📚 TL Guide"
    ])

# Tab 1 — Model Explorer
with tab1:
    st.markdown(
        "### 🏗️ Pretrained Model Explorer")

    col1, col2 = st.columns([1, 2])

    with col1:
        sel_model = st.selectbox(
            "Select model:",
            list(MODELS.keys()))
        model = MODELS[sel_model]

        st.markdown(
            "<div style='background:#1a1a2e;"
            "border:2px solid " +
            model['color'] + ";"
            "border-radius:12px;"
            "padding:20px'>"
            "<h2 style='color:" +
            model['color'] +
            ";margin:0'>" + sel_model +
            "</h2>"
            "<p style='color:#8b949e;"
            "margin:4px 0'>Year: " +
            str(model['year']) + "</p>"
            "</div>",
            unsafe_allow_html=True)

        st.markdown("")
        c1, c2 = st.columns(2)
        c1.metric("Parameters",
                  f"{model['params']:,}")
        c2.metric("Top-1 Accuracy",
                  str(model['top1_acc']) +
                  "%")
        c1.metric("Top-5 Accuracy",
                  str(model['top5_acc']) +
                  "%")
        c2.metric("Layers",
                  model['layers'])
        c1.metric("Input Size",
                  str(model['input']) +
                  "×" + str(model['input']))
        c2.metric("Model Size",
                  str(round(
                      model['params'] *
                      4 / 1e6, 1)) + " MB")

        st.markdown("#### ✅ Strengths")
        for s in model['strengths']:
            st.markdown("• " + s)

        st.markdown("#### ❌ Weaknesses")
        for w in model['weaknesses']:
            st.markdown("• " + w)

    with col2:
        # Layer architecture
        st.markdown(
            "#### 🏗️ Architecture Layers")
        layers = model['layer_groups']
        n_l    = len(layers)

        fig_layers = go.Figure()
        for i, (name, size, pretrained) in \
                enumerate(layers):
            y     = (n_l - i) * 1.2
            color = model['color'] \
                if pretrained else '#95a5a6'

            fig_layers.add_shape(
                type='rect',
                x0=0.1, y0=y-0.4,
                x1=4.9, y1=y+0.4,
                fillcolor=color,
                line=dict(
                    color='white', width=1),
                opacity=0.8)

            fig_layers.add_annotation(
                x=2.5, y=y,
                text=name,
                showarrow=False,
                font=dict(
                    color='white', size=10))

            if size > 0:
                fig_layers.add_annotation(
                    x=5.2, y=y,
                    text=str(size),
                    showarrow=False,
                    font=dict(
                        color='#8b949e',
                        size=9),
                    xanchor='left')

        fig_layers.update_layout(
            showlegend=False,
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[0, 6]),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False),
            plot_bgcolor='#0d1117',
            paper_bgcolor='#0d1117',
            height=500,
            margin=dict(
                l=10, r=10,
                t=10, b=10)
        )
        st.plotly_chart(
            fig_layers,
            use_container_width=True)

    # Model comparison radar
    st.markdown("---")
    st.markdown("#### 📊 Model Comparison Radar")
    metrics_norm = {
        'Accuracy':    [
            MODELS[m]['top1_acc'] / 80
            for m in MODELS],
        'Efficiency':  [
            1 - MODELS[m]['params'] /
            150_000_000
            for m in MODELS],
        'Speed':       [0.5, 0.7, 0.95,
                        0.6, 0.85],
        'Size Score':  [
            1 - MODELS[m]['params'] /
            150_000_000
            for m in MODELS],
        'Depth':       [
            min(1, MODELS[m]['layers'] / 200)
            for m in MODELS]
    }

    cats = list(metrics_norm.keys()) + \
           [list(metrics_norm.keys())[0]]
    fig_radar = go.Figure()
    colors_r  = [m['color']
                  for m in MODELS.values()]

    for i, mname in enumerate(MODELS):
        vals = [metrics_norm[k][i]
                for k in list(
                    metrics_norm.keys())] + \
               [metrics_norm[
                    list(metrics_norm.keys()
                         )[0]][i]]
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals, theta=cats,
                fill='toself',
                name=mname,
                line=dict(
                    color=colors_r[i],
                    width=1.5),
                opacity=0.6
            ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                range=[0, 1])),
        title='Model Comparison Radar',
        height=450,
        template='plotly_dark'
    )
    st.plotly_chart(
        fig_radar,
        use_container_width=True)

# Tab 2 — Strategy Simulator
with tab2:
    st.markdown(
        "### ⚙️ Transfer Learning "
        "Strategy Simulator")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("#### ⚙️ Config")
        sim_model = st.selectbox(
            "Pretrained Model:",
            list(MODELS.keys()),
            key="sim_model")
        target_ds = st.selectbox(
            "Target Dataset:",
            list(TARGET_DATASETS.keys()))
        strategy  = st.selectbox(
            "Transfer Strategy:", [
                "Feature Extraction",
                "Fine-tune Top Layers",
                "Fine-tune All Layers",
                "Train from Scratch"
            ])
        n_epochs_s = st.slider(
            "Epochs:", 10, 50, 30)

        ds = TARGET_DATASETS[target_ds]

        st.markdown("---")
        st.markdown("#### 📊 Dataset Info")
        st.metric("Dataset Size",
                  f"{ds['size']:,}")
        st.metric("Classes",
                  ds['classes'])
        st.metric("Domain Gap",
                  ds['domain_gap'])
        st.info(
            "Recommended: **" +
            ds['recommended'] + "**")

        # Strategy explanation
        strategy_desc = {
            "Feature Extraction":
                "Freeze ALL pretrained layers. "
                "Only train new classification head. "
                "Fast, works with tiny datasets.",
            "Fine-tune Top Layers":
                "Freeze early layers, "
                "unfreeze last few conv blocks. "
                "Good balance of speed and accuracy.",
            "Fine-tune All Layers":
                "Unfreeze everything with "
                "small learning rate. "
                "Best accuracy but needs data.",
            "Train from Scratch":
                "Ignore pretrained weights. "
                "Train everything randomly. "
                "Needs huge dataset."
        }
        st.info(strategy_desc[strategy])

        if st.button(
            "🚀 Run Simulation",
            type="primary",
            use_container_width=True
        ):
            with st.spinner("Simulating..."):
                results = simulate_training(
                    sim_model, strategy,
                    target_ds, n_epochs_s)
                st.session_state\
                    .tl_results = {
                    'results':  results,
                    'model':    sim_model,
                    'strategy': strategy,
                    'dataset':  target_ds
                }
            st.success(
                "✅ Final val acc: " +
                str(round(
                    results['final_val']
                    * 100, 1)) + "%")

    with col2:
        if st.session_state.tl_results:
            r  = st.session_state\
                .tl_results['results']
            ep = list(range(
                1, len(r['train_acc'])+1))

            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=ep,
                y=[v*100
                   for v in r['train_acc']],
                mode='lines',
                name='Train Accuracy',
                line=dict(
                    color='#3498db',
                    width=2.5)
            ))
            fig_acc.add_trace(go.Scatter(
                x=ep,
                y=[v*100
                   for v in r['val_acc']],
                mode='lines',
                name='Val Accuracy',
                line=dict(
                    color='#2ecc71',
                    width=2.5,
                    dash='dash')
            ))
            fig_acc.update_layout(
                title=st.session_state
                      .tl_results['strategy'] +
                      ' — ' +
                      st.session_state
                      .tl_results['model'],
                xaxis_title='Epoch',
                yaxis_title='Accuracy (%)',
                height=350,
                template='plotly_dark',
                yaxis_range=[0, 100]
            )
            st.plotly_chart(
                fig_acc,
                use_container_width=True)

            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=ep, y=r['train_loss'],
                mode='lines',
                name='Train Loss',
                line=dict(
                    color='#e74c3c',
                    width=2.5)
            ))
            fig_loss.add_trace(go.Scatter(
                x=ep, y=r['val_loss'],
                mode='lines',
                name='Val Loss',
                line=dict(
                    color='#f39c12',
                    width=2.5,
                    dash='dash')
            ))
            fig_loss.update_layout(
                title='Loss Curves',
                xaxis_title='Epoch',
                yaxis_title='Loss',
                height=300,
                template='plotly_dark'
            )
            st.plotly_chart(
                fig_loss,
                use_container_width=True)

            c1, c2, c3 = st.columns(3)
            c1.metric("Final Val Acc",
                      str(round(
                          r['final_val'] *
                          100, 1)) + "%")
            c2.metric("Best Train Acc",
                      str(round(
                          max(r['train_acc'])
                          * 100, 1)) + "%")
            c3.metric("Min Val Loss",
                      round(
                          min(r['val_loss']),
                          3))
        else:
            st.info(
                "Configure and run "
                "simulation to see results!")

# Tab 3 — Layer Freezing
with tab3:
    st.markdown("### 🔒 Layer Freezing Visualizer")
    st.markdown(
        "Which layers to freeze vs train "
        "is the key decision in transfer learning.")

    col1, col2 = st.columns([1, 2])

    with col1:
        freeze_model = st.selectbox(
            "Model:", list(MODELS.keys()),
            key="freeze_model")
        freeze_pct   = st.slider(
            "Freeze percentage:",
            0, 100, 80,
            help="% of layers to freeze")
        lr_frozen    = st.select_slider(
            "Learning rate (unfrozen):",
            [0.00001, 0.0001, 0.001,
             0.01, 0.1],
            value=0.0001)

        frozen, trainable = get_frozen_params(
            freeze_model, freeze_pct/100)

        st.markdown("---")
        st.metric("🔒 Frozen Params",
                  f"{frozen:,}")
        st.metric("🔓 Trainable Params",
                  f"{trainable:,}")
        st.metric("Total Params",
                  f"{MODELS[freeze_model]['params']:,}")
        st.metric("Trainable %",
                  str(100 - freeze_pct) + "%")

        st.markdown("---")
        st.markdown("#### 💡 Rules of Thumb")
        st.markdown("""
        - **Small dataset + similar domain:**
          Freeze everything (Feature Extraction)
        - **Small dataset + different domain:**
          Freeze early, fine-tune later layers
        - **Large dataset + similar domain:**
          Fine-tune all with small LR
        - **Large dataset + different domain:**
          Fine-tune all or train from scratch
        """)

    with col2:
        # Layer freezing visualization
        model  = MODELS[freeze_model]
        layers = model['layer_groups']
        n_l    = len(layers)
        n_frozen = int(
            n_l * freeze_pct / 100)

        fig_freeze = go.Figure()

        for i, (name, size, _) in \
                enumerate(layers):
            is_frozen = i < n_frozen
            y = (n_l - i) * 1.2
            color = '#95a5a6' \
                if is_frozen else '#2ecc71'
            label = "🔒 FROZEN" \
                if is_frozen else "🔓 TRAINABLE"

            fig_freeze.add_shape(
                type='rect',
                x0=0.1, y0=y-0.45,
                x1=3.9, y1=y+0.45,
                fillcolor=color,
                line=dict(
                    color='white', width=1),
                opacity=0.7)

            fig_freeze.add_annotation(
                x=2.0, y=y,
                text=name[:20],
                showarrow=False,
                font=dict(
                    color='white', size=9))

            fig_freeze.add_annotation(
                x=4.5, y=y,
                text=label,
                showarrow=False,
                font=dict(
                    color=color, size=9),
                xanchor='left')

        # Freeze boundary line
        if 0 < n_frozen < n_l:
            boundary_y = (n_l - n_frozen) \
                          * 1.2 + 0.6
            fig_freeze.add_hline(
                y=boundary_y,
                line_color='#f39c12',
                line_width=3,
                line_dash='dash',
                annotation_text=
                    '← Freeze boundary',
                annotation_font_color='#f39c12')

        fig_freeze.update_layout(
            showlegend=False,
            title='Layer Freezing — ' +
                  freeze_model + ' (' +
                  str(freeze_pct) +
                  '% frozen)',
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[0, 7]),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False),
            plot_bgcolor='#0d1117',
            paper_bgcolor='#0d1117',
            height=500,
            margin=dict(
                l=10, r=10,
                t=40, b=10)
        )
        st.plotly_chart(
            fig_freeze,
            use_container_width=True)

    # Freezing strategy simulation
    st.markdown("---")
    st.markdown(
        "#### 📈 Accuracy vs Freeze Percentage")

    freeze_pcts = list(range(0, 101, 10))
    accs_sim    = []
    np.random.seed(42)
    for fp in freeze_pcts:
        # Sweet spot around 70-80%
        base = 0.75
        if fp == 0:
            acc = base - 0.05 + \
                  np.random.normal(0, 0.01)
        elif fp == 100:
            acc = base - 0.08 + \
                  np.random.normal(0, 0.01)
        else:
            peak  = 75
            dist  = abs(fp - peak)
            acc   = base - dist * 0.002 + \
                    np.random.normal(0, 0.01)
        accs_sim.append(
            max(0.5, min(0.95, acc)))

    fig_fz = go.Figure()
    fig_fz.add_trace(go.Scatter(
        x=freeze_pcts,
        y=[a*100 for a in accs_sim],
        mode='lines+markers',
        line=dict(
            color='#3498db', width=2.5),
        marker=dict(size=8),
        name='Val Accuracy'
    ))
    fig_fz.add_vline(
        x=freeze_pcts[
            accs_sim.index(max(accs_sim))],
        line_dash='dash',
        line_color='#2ecc71',
        annotation_text='Sweet spot')
    fig_fz.update_layout(
        title='Val Accuracy vs '
              'Freeze Percentage '
              '(simulated)',
        xaxis_title='Layers Frozen (%)',
        yaxis_title='Validation Accuracy (%)',
        height=350,
        template='plotly_dark',
        yaxis_range=[40, 100]
    )
    st.plotly_chart(fig_fz,
                    use_container_width=True)

# Tab 4 — Compare All
with tab4:
    st.markdown(
        "### 📊 Strategy × Model Comparison")

    target_comp = st.selectbox(
        "Target dataset:",
        list(TARGET_DATASETS.keys()),
        key="comp_dataset")

    strategies = [
        "Feature Extraction",
        "Fine-tune Top Layers",
        "Fine-tune All Layers",
        "Train from Scratch"
    ]

    # Simulate all combos
    results_matrix = {}
    for m in MODELS:
        results_matrix[m] = {}
        for s in strategies:
            r = simulate_training(
                m, s, target_comp, 30)
            results_matrix[m][s] = \
                round(r['final_val'] * 100, 1)

    # Heatmap
    matrix_data = np.array([
        [results_matrix[m][s]
         for s in strategies]
        for m in MODELS
    ])

    fig_heat = px.imshow(
        matrix_data,
        x=strategies,
        y=list(MODELS.keys()),
        title='Validation Accuracy (%) — ' +
              target_comp,
        color_continuous_scale='RdYlGn',
        zmin=40, zmax=90,
        text_auto=True
    )
    fig_heat.update_layout(
        height=400,
        template='plotly_dark',
        xaxis_tickangle=-15)
    st.plotly_chart(fig_heat,
                    use_container_width=True)

    # Best combo
    best_acc = 0
    best_m   = ""
    best_s   = ""
    for m in MODELS:
        for s in strategies:
            if results_matrix[m][s] > best_acc:
                best_acc = results_matrix[m][s]
                best_m = m
                best_s = s

    st.success(
        "🏆 Best combination: **" + best_m +
        "** with **" + best_s + "** — " +
        str(best_acc) + "% accuracy")

    # Strategy comparison bar
    strategy_avg = {
        s: round(np.mean([
            results_matrix[m][s]
            for m in MODELS]), 1)
        for s in strategies
    }

    fig_strat = px.bar(
        x=list(strategy_avg.keys()),
        y=list(strategy_avg.values()),
        title='Average Accuracy by Strategy '
              '(across all models)',
        color=list(strategy_avg.values()),
        color_continuous_scale='RdYlGn',
        text=list(strategy_avg.values())
    )
    fig_strat.update_traces(
        texttemplate='%{text}%',
        textposition='outside')
    fig_strat.update_layout(
        height=350,
        template='plotly_dark',
        yaxis_range=[40, 100])
    st.plotly_chart(fig_strat,
                    use_container_width=True)

# Tab 5 — Domain Adaptation
with tab5:
    st.markdown("### 🎯 Domain Adaptation Guide")
    st.markdown(
        "How similar is your target domain "
        "to ImageNet? This determines your strategy.")

    # Domain similarity matrix
    domains = [
        "Natural Photos",
        "Medical Images",
        "Satellite Images",
        "Sketches/Drawings",
        "Microscopy",
        "Thermal Images",
        "X-ray/CT Scans",
        "Synthetic/CGI"
    ]

    sim_matrix = np.array([
        [1.0, 0.3, 0.5, 0.4, 0.2, 0.3, 0.2, 0.6],
        [0.3, 1.0, 0.3, 0.2, 0.5, 0.4, 0.8, 0.3],
        [0.5, 0.3, 1.0, 0.3, 0.2, 0.4, 0.2, 0.5],
        [0.4, 0.2, 0.3, 1.0, 0.2, 0.2, 0.1, 0.6],
        [0.2, 0.5, 0.2, 0.2, 1.0, 0.3, 0.6, 0.2],
        [0.3, 0.4, 0.4, 0.2, 0.3, 1.0, 0.5, 0.3],
        [0.2, 0.8, 0.2, 0.1, 0.6, 0.5, 1.0, 0.2],
        [0.6, 0.3, 0.5, 0.6, 0.2, 0.3, 0.2, 1.0]
    ])

    fig_dom = px.imshow(
        sim_matrix,
        x=domains, y=domains,
        title='Domain Similarity Matrix '
              '(1.0 = identical)',
        color_continuous_scale='Greens',
        zmin=0, zmax=1,
        text_auto='.1f'
    )
    fig_dom.update_layout(
        height=500,
        template='plotly_dark',
        xaxis_tickangle=-30)
    st.plotly_chart(
        fig_dom,
        use_container_width=True)

    # Strategy recommendation matrix
    st.markdown(
        "#### 🗺️ Strategy Selection Guide")
    guide_df = pd.DataFrame({
        'Dataset Size': [
            'Small (<5K)',
            'Small (<5K)',
            'Large (>50K)',
            'Large (>50K)'
        ],
        'Domain Similarity': [
            'High (Natural Photos)',
            'Low (Medical/Satellite)',
            'High (Natural Photos)',
            'Low (Medical/Satellite)'
        ],
        'Recommended Strategy': [
            'Feature Extraction',
            'Fine-tune Top 2-3 Layers',
            'Fine-tune All Layers',
            'Fine-tune All or Scratch'
        ],
        'Expected Accuracy': [
            '~75-85%', '~65-75%',
            '~85-95%', '~80-90%'
        ],
        'Training Time': [
            'Minutes', 'Hours',
            'Hours', 'Days'
        ]
    })
    st.dataframe(guide_df,
                 use_container_width=True,
                 hide_index=True)

    # Real-world examples
    st.markdown(
        "#### 🌍 Real-World Examples")
    examples = [
        {
            "Use Case":       "COVID-19 Detection",
            "Source Model":   "ResNet50 (ImageNet)",
            "Target":         "Chest X-rays",
            "Strategy":       "Fine-tune top layers",
            "Reported Acc":   "~95%",
            "Dataset Size":   "~5,000 images"
        },
        {
            "Use Case":       "Plant Disease",
            "Source Model":   "VGG16 (ImageNet)",
            "Target":         "Leaf images",
            "Strategy":       "Fine-tune all",
            "Reported Acc":   "~98%",
            "Dataset Size":   "54,306 images"
        },
        {
            "Use Case":       "Food Recognition",
            "Source Model":   "InceptionV3",
            "Target":         "Food-101",
            "Strategy":       "Fine-tune all",
            "Reported Acc":   "~88%",
            "Dataset Size":   "101,000 images"
        },
        {
            "Use Case":       "Signature Verify",
            "Source Model":   "VGG16",
            "Target":         "Signatures",
            "Strategy":       "Feature extraction",
            "Reported Acc":   "~95%",
            "Dataset Size":   "~2,000 images"
        }
    ]
    ex_df = pd.DataFrame(examples)
    st.dataframe(ex_df,
                 use_container_width=True,
                 hide_index=True)

# Tab 6 — Learn
with tab6:
    st.markdown("### 📚 Transfer Learning Guide")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### 🧠 Why Transfer Learning?

        Training deep nets from scratch needs:
        - Millions of labeled images
        - Weeks of GPU time
        - Expertise to avoid pitfalls

        **Transfer learning solves this by:**
        Reusing features learned on large
        datasets (ImageNet: 1.2M images,
        1000 classes) for your task.

        Early layers learn universal features:
        - Layer 1: Edges, colors
        - Layer 2: Textures, corners
        - Layer 3: Patterns, shapes
        - Layer 4: Object parts
        - Layer 5: High-level objects

        These features transfer well to
        almost ANY visual domain!

        #### 📊 When Each Strategy Works

        **Feature Extraction:**
        Best when your dataset is tiny
        (<1000 images) and domain is similar.
        Risk of catastrophic forgetting is zero.

        **Fine-tuning:**
        Best when you have more data and
        want to adapt features. Use small
        learning rate (10-100× smaller than
        original training).

        **Train from scratch:**
        Only if you have huge dataset
        (millions) AND very different domain
        (e.g. medical imaging at pixel level).
        """)

    with col2:
        st.markdown("""
        #### ⚙️ Practical Fine-Tuning Recipe

```python
        # 1. Load pretrained model
        base = ResNet50(
            weights='imagenet',
            include_top=False)

        # 2. Freeze base layers
        base.trainable = False

        # 3. Add custom head
        x = GlobalAvgPool2D()(base.output)
        x = Dense(256, activation='relu')(x)
        out = Dense(n_classes,
                    activation='softmax')(x)
        model = Model(base.input, out)

        # 4. Train head only first
        model.compile(
            optimizer=Adam(1e-3),
            loss='categorical_crossentropy')
        model.fit(train_data, epochs=10)

        # 5. Unfreeze top layers
        for layer in base.layers[-20:]:
            layer.trainable = True

        # 6. Fine-tune with smaller LR
        model.compile(
            optimizer=Adam(1e-5))
        model.fit(train_data, epochs=20)
```

        #### 🔥 Learning Rate Strategy

        | Phase | LR | Why |
        |-------|-----|-----|
        | Head training | 1e-3 | New layers |
        | Fine-tune top | 1e-4 | Careful |
        | Fine-tune all | 1e-5 | Very careful |

        Use **discriminative learning rates:**
        Earlier layers get smaller LR,
        later layers get larger LR.
        """)

    st.markdown("---")
    st.markdown("#### 🎯 Interview Questions")
    qs = [
        ("What is transfer learning?",
         "Using a model trained on one task/dataset "
         "as the starting point for a different "
         "but related task. Leverages features "
         "learned on large datasets."),
        ("Feature extraction vs fine-tuning?",
         "Feature extraction: freeze all pretrained "
         "layers, only train new head. Fine-tuning: "
         "unfreeze some/all pretrained layers and "
         "continue training with small LR."),
        ("Why use a small learning rate for fine-tuning?",
         "To avoid catastrophic forgetting — "
         "destroying useful pretrained features "
         "by making large weight updates. "
         "Small LR makes subtle adjustments."),
        ("What is catastrophic forgetting?",
         "When fine-tuning on new data causes "
         "the model to forget previously learned "
         "features. Mitigated by small LR, "
         "freezing early layers, EWC regularization."),
        ("Which layers to freeze?",
         "Early layers learn universal features "
         "(edges, textures) — always safe to freeze. "
         "Later layers learn task-specific features "
         "— unfreeze these for fine-tuning.")
    ]
    for q, a in qs:
        with st.expander("❓ " + q):
            st.markdown("**Answer:** " + a)

st.markdown("---")
st.markdown(
    "Built by **Jyotiraditya** | "
    "Transfer Learning Explorer | "
    "Phase 4: Deep Learning"
)