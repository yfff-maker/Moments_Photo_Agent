<template>
  <view class="app-shell">
    <!-- Left Sidebar (P1 Valerio.ai minimalist style) -->
    <view class="sidebar" :class="{ collapsed: sidebarCollapsed }">
      <view class="sidebar-top">
        <view class="brand" @click="startNewChat">
          <view class="brand-icon">
            <text class="brand-emoji">✦</text>
          </view>
          <text v-if="!sidebarCollapsed" class="brand-name">Moments.ai</text>
        </view>
        <view class="collapse-btn" @click="sidebarCollapsed = !sidebarCollapsed">
          <text class="collapse-glyph">{{ sidebarCollapsed ? "»" : "◧" }}</text>
        </view>
      </view>

      <view v-if="!sidebarCollapsed" class="sidebar-body">
        <!-- New Chat CTA -->
        <view class="new-chat-btn" @click="startNewChat()">
          <text class="new-chat-plus">＋</text>
          <text class="new-chat-label">新建对话</text>
        </view>

        <!-- Search -->
        <view class="search-box">
          <text class="search-icon">⌕</text>
          <input
            v-model="searchQuery"
            class="search-input"
            placeholder="搜索历史策展..."
            placeholder-style="color:#a1a7b3;font-size:13px"
          />
        </view>

        <!-- Primary Navigation -->
        <view class="nav-list">
          <view class="nav-item" :class="{ active: activeNav === 'chat' && workMode === 'agent' }" @click="switchMode('agent')">
            <text class="nav-icon">◎</text>
            <text class="nav-label">AI 智能直出</text>
          </view>
          <view class="nav-item" :class="{ active: activeNav === 'chat' && workMode === 'pool' }" @click="switchMode('pool')">
            <text class="nav-icon">⊞</text>
            <text class="nav-label">候选池自选</text>
            <text class="nav-badge">{{ poolSize }}张</text>
          </view>
          <view class="nav-item" :class="{ active: showAlbumModal }" @click="openAlbumModal">
            <text class="nav-icon">▦</text>
            <text class="nav-label">我的相册</text>
            <text v-if="healthInfo.usable_photos" class="nav-badge">{{ healthInfo.usable_photos }}</text>
          </view>
          <view class="nav-item" :class="{ active: showTemplateModal }" @click="showTemplateModal = true">
            <text class="nav-icon">◫</text>
            <text class="nav-label">拼图模板</text>
          </view>
        </view>

        <view class="divider" />

        <!-- Recent Chats -->
        <view class="recent-header">
          <text class="section-caption">RECENT CHATS ({{ sessions.length }})</text>
        </view>
        <scroll-view scroll-y class="recent-list">
          <view
            v-for="sess in filteredSessions"
            :key="sess.id"
            class="recent-item"
            :class="{ active: sess.id === activeSessionId }"
            @click="switchSession(sess.id)"
          >
            <text class="recent-dot" :class="{ running: sess.sending }">{{ sess.sending ? "●" : "○" }}</text>
            <text class="recent-title">{{ sess.title }}</text>
            <text class="recent-del" @click.stop="deleteSession(sess.id)">×</text>
          </view>
          <view v-if="!filteredSessions.length" class="recent-empty">
            <text>暂无历史策展</text>
          </view>
        </scroll-view>

        <!-- Bottom Status Card (matches P1 lavender gradient card) -->
        <view class="status-card">
          <view class="status-card-header">
            <text class="status-title">SigLIP 2</text>
            <text class="status-pill">{{ healthInfo.embedder_dim ? `${healthInfo.embedder_dim}D` : "ONLINE" }}</text>
          </view>
          <text class="status-desc">
            {{
              healthInfo.status === "ok"
                ? `已索引 ${healthInfo.usable_photos} 张可用照片 · LangGraph 多轮记忆就绪`
                : "正在连接 FastAPI 后端 (127.0.0.1:8000)..."
            }}
          </text>
          <view class="status-link" @click="fetchHealth">
            <text>刷新状态</text>
            <text>↗</text>
          </view>
        </view>
      </view>
    </view>

    <!-- Main Workspace -->
    <view class="main-panel">
      <!-- Top Header -->
      <view class="topbar">
        <view class="topbar-left">
          <view v-if="sidebarCollapsed" class="mobile-menu-btn" @click="sidebarCollapsed = false">
            <text>☰</text>
          </view>
          <view class="model-pill" @click="showTemplateModal = true">
            <text class="model-pill-text">Moments Agent · {{ currentTemplateObj.shortName }}</text>
            <text class="model-pill-caret">▾</text>
          </view>
          <view v-if="isStaticDemo" class="hitl-badge">
            <text class="hitl-dot" />
            <text>GitHub Pages 静态演示模式 · 本地启动后端可接入真实相册</text>
          </view>
          <view v-else-if="currentBackendSessionId" class="hitl-badge">
            <text class="hitl-dot" />
            <text>多轮记忆中 · 可直接说“第2张换成...”</text>
          </view>
          <view v-if="activeSessionId" class="topbar-new-btn" @click="startNewChat()">
            <text>＋ 新对话</text>
          </view>
        </view>
        <view class="user-profile">
          <view class="user-meta">
            <text class="user-name">Moments Studio</text>
            <text class="user-sub">{{ healthInfo.embedder || "SigLIP 2 + Qdrant" }}</text>
          </view>
          <view class="user-avatar">
            <text>M</text>
          </view>
        </view>
      </view>

      <!-- Center Content: Welcome Screen OR Chat Stream -->
      <scroll-view scroll-y class="chat-scroll" :scroll-top="scrollTop">
        <!-- Empty Welcome View (faithful to P1) -->
        <view v-if="messages.length === 0" class="welcome-wrap">
          <view class="welcome-hero">
            <text class="welcome-gradient">Hello, 朋友圈选图</text>
            <text class="welcome-sub">今天想拼一组什么氛围的照片？</text>
          </view>

          <!-- 3 Quick-Start Cards with P1 top lavender wash -->
          <view class="quick-grid">
            <view
              v-for="card in quickCards"
              :key="card.layout"
              class="quick-card"
              :class="{ selected: selectedLayout === card.layout }"
              @click="applyQuickCard(card)"
            >
              <view class="quick-card-top">
                <view class="quick-icon-badge">
                  <view class="mini-wireframe" :class="`wf-${card.layout}`">
                    <view v-if="card.layout === 'vertical_strip'" class="wf-col">
                      <view class="wf-box" />
                      <view class="wf-box hero" />
                      <view class="wf-box" />
                    </view>
                    <view v-else-if="card.layout === 'top_hero_bottom_two'" class="wf-col">
                      <view class="wf-box hero top-big" />
                      <view class="wf-row">
                        <view class="wf-box" />
                        <view class="wf-box" />
                      </view>
                    </view>
                    <view v-else class="wf-row full-h">
                      <view class="wf-box hero left-big" />
                      <view class="wf-col">
                        <view class="wf-box" />
                        <view class="wf-box" />
                      </view>
                    </view>
                  </view>
                </view>
                <text class="quick-tag">{{ card.ratio }}</text>
              </view>
              <text class="quick-title">{{ card.title }}</text>
              <text class="quick-desc">{{ card.desc }}</text>
            </view>
          </view>
        </view>

        <!-- Active Conversation Stream -->
        <view v-else class="messages-container">
          <view v-for="(msg, mIdx) in messages" :key="mIdx" class="msg-row" :class="msg.role">
            <!-- User Bubble -->
            <view v-if="msg.role === 'user'" class="user-bubble">
              <view v-if="msg.heroPreview" class="bubble-hero-row">
                <image :src="msg.heroPreview" mode="aspectFill" class="bubble-hero-thumb" />
                <view class="bubble-hero-info">
                  <text class="bubble-tag">{{ msg.isRefine ? "局部重选指令" : "已选主图" }}</text>
                  <text class="bubble-tpl">模板：{{ getTemplateName(msg.layout) }}</text>
                </view>
              </view>
              <text class="bubble-text">{{ msg.text }}</text>
            </view>

            <!-- Agent Response Card -->
            <view v-else class="agent-card">
              <view class="agent-header">
                <view class="agent-avatar">✦</view>
                <text class="agent-title">Moments Agent</text>
                <text v-if="msg.loading" class="agent-status running">思考与召回中...</text>
                <text v-else-if="msg.error" class="agent-status err">执行异常</text>
                <text v-else class="agent-status done">策展完成</text>
              </view>

              <!-- Live LangGraph Step Pills -->
              <view v-if="msg.steps && msg.steps.length" class="steps-wrap">
                <view v-for="(st, sIdx) in msg.steps" :key="sIdx" class="step-chip">
                  <text class="step-dot">●</text>
                  <text class="step-text">{{ st }}</text>
                </view>
              </view>

              <view v-if="msg.error" class="error-box">
                <text>{{ msg.error }}</text>
              </view>

              <!-- Final Collage Result -->
              <view v-if="msg.result" class="result-body">
                <view class="collage-stage">
                  <image
                    v-if="msg.result.moments_grid_url"
                    :src="msg.result.moments_grid_url"
                    mode="widthFix"
                    class="collage-image"
                    @click="previewImage(msg.result.moments_grid_url)"
                  />
                  <view class="collage-actions">
                    <view class="action-btn" @click="previewImage(msg.result.moments_grid_url)">
                      <text>🔍 大图预览</text>
                    </view>
                    <view class="action-btn" @click="openCollageEditor(msg)">
                      <text>✂ 编辑微调</text>
                    </view>
                    <view class="action-btn" @click="openPoolFromResult(msg)">
                      <text>⊞ 候选池自选</text>
                    </view>
                    <view class="action-btn primary" @click="saveCollage(msg.result.moments_grid_url)">
                      <text>⬇ 保存成片</text>
                    </view>
                  </view>
                </view>

                <!-- Aesthetic Reasoning -->
                <view v-if="msg.result.aesthetic_reason" class="reason-box">
                  <text class="reason-label">审美策展理由</text>
                  <text class="reason-text">{{ msg.result.aesthetic_reason }}</text>
                </view>

                <!-- Selected Companion Slots + 1-Click HITL Swap -->
                <view v-if="msg.result.selected_photos && msg.result.selected_photos.length" class="slots-section">
                  <text class="slots-title">配图槽位（点击可局部替换，保留其余图片）</text>
                  <view class="slots-row">
                    <view
                      v-for="p in msg.result.selected_photos"
                      :key="p.photo_id"
                      class="slot-card"
                      @click="quickSwapSlot(p.slot)"
                    >
                      <image
                        :src="photoImageUrl(p.photo_id)"
                        mode="aspectFill"
                        class="slot-thumb"
                      />
                      <view class="slot-meta">
                        <text class="slot-num">配图 #{{ p.slot }}</text>
                        <text class="slot-score">ΔE {{ Number(p.color_delta_e).toFixed(1) }}</text>
                      </view>
                      <view class="slot-swap-tag">换第{{ p.slot }}张</view>
                    </view>
                  </view>
                </view>
              </view>

              <!-- Interactive AI Candidate Pool (10 / 20 / 30) -->
              <view v-if="msg.pool" class="pool-body">
                <view class="pool-toolbar">
                  <view class="pool-meta-col">
                    <text class="pool-heading">AI 预筛选候选池（共 {{ msg.pool.actual_count }} 张，点击勾选配图）</text>
                    <text class="pool-sub">
                      已选 {{ msg.poolPicked.length }} 张 · 当前模板「{{ getTemplateName(selectedLayout) }}」推荐选 {{ currentTemplateObj.targetCount }} 张
                    </text>
                  </view>
                  <view class="pool-size-pills">
                    <view
                      v-for="sz in POOL_SIZES"
                      :key="sz"
                      class="pool-size-btn"
                      :class="{ active: msg.pool.requested_pool_size === sz }"
                      @click="switchCardPoolSize(msg, sz)"
                    >
                      <text>{{ sz }}张</text>
                    </view>
                  </view>
                </view>

                <view class="pool-grid">
                  <view
                    v-for="cand in msg.pool.candidates"
                    :key="cand.photo_id"
                    class="pool-tile"
                    :class="{ picked: getPoolPickOrder(msg, cand.photo_id) > 0 }"
                    @click="togglePoolPick(msg, cand.photo_id)"
                  >
                    <image :src="photoImageUrl(cand.photo_id)" mode="aspectFill" class="pool-img" />
                    <view class="pool-rank-badge">#{{ cand.rank }}</view>
                    <view
                      v-if="getPoolPickOrder(msg, cand.photo_id) > 0"
                      class="pool-check-badge"
                    >
                      {{ getPoolPickOrder(msg, cand.photo_id) }}
                    </view>
                    <view
                      class="pool-zoom-btn"
                      @click.stop="previewImage(photoImageUrl(cand.photo_id))"
                    >
                      <text>🔍</text>
                    </view>
                    <view class="pool-tile-footer">
                      <text class="pool-tier">{{ TIER_LABELS[cand.strategy_tier] || "相似" }}</text>
                      <text class="pool-de">ΔE {{ Number(cand.color_delta_e).toFixed(0) }}</text>
                    </view>
                  </view>
                </view>

                <view class="pool-footer-bar">
                  <view class="pool-footer-left">
                    <text class="pool-footer-tip">
                      {{
                        msg.poolPicked.length
                          ? `已按顺序勾选 ${msg.poolPicked.length} 张配图`
                          : "点击上方照片即可自由挑选（最多 8 张）"
                      }}
                    </text>
                  </view>
                  <view class="pool-footer-actions">
                    <view
                      v-if="msg.poolPicked.length"
                      class="action-btn"
                      @click="msg.poolPicked = []"
                    >
                      <text>清空</text>
                    </view>
                    <view
                      class="action-btn primary"
                      :class="{ disabled: !msg.poolPicked.length || msg.composing }"
                      @click="composeFromPool(msg)"
                    >
                      <text>{{ msg.composing ? "合成中..." : `用已选 ${msg.poolPicked.length} 张生成拼图` }}</text>
                    </view>
                  </view>
                </view>
              </view>
            </view>
          </view>
        </view>
      </scroll-view>

      <!-- Bottom Floating Pill Input Bar (P1 style + Upload + 3-Template Switcher + Candidate Pool) -->
      <view class="composer-area">
        <!-- Mode & Candidate Pool Size Bar -->
        <view class="mode-bar">
          <view class="mode-segment">
            <view
              class="mode-seg-btn"
              :class="{ active: workMode === 'agent' }"
              @click="workMode = 'agent'"
            >
              <text>✦ AI 智能直出</text>
            </view>
            <view
              class="mode-seg-btn"
              :class="{ active: workMode === 'pool' }"
              @click="workMode = 'pool'"
            >
              <text>⊞ 候选池自选</text>
            </view>
          </view>
          <view v-if="workMode === 'pool'" class="pool-size-pills">
            <text class="pool-size-label">候选池：</text>
            <view
              v-for="sz in POOL_SIZES"
              :key="sz"
              class="pool-size-btn"
              :class="{ active: poolSize === sz }"
              @click="poolSize = sz"
            >
              <text>{{ sz }}张</text>
            </view>
          </view>
        </view>

        <!-- Attached Hero Preview Pill -->
        <view v-if="selectedHero" class="attached-bar">
          <view class="attached-pill">
            <image :src="selectedHero.previewUrl" mode="aspectFill" class="attached-thumb" />
            <text class="attached-name">{{ selectedHero.photoId }}</text>
            <text class="attached-clear" @click="selectedHero = null">×</text>
          </view>
          <view class="attached-tpl-row">
            <view
              v-for="tpl in templates"
              :key="tpl.id"
              class="tpl-mini-btn"
              :class="{ active: selectedLayout === tpl.id }"
              @click="selectedLayout = tpl.id"
            >
              <text>{{ tpl.shortName }}</text>
            </view>
          </view>
        </view>

        <view class="composer-pill">
          <!-- Upload Button -->
          <view class="icon-btn" title="上传主图" @click="chooseAndUploadPhoto">
            <text class="icon-glyph">＋</text>
          </view>
          <!-- Pick from Indexed Album -->
          <view class="icon-btn subtle" title="从相册选主图" @click="openAlbumModal">
            <text class="icon-glyph">🖼</text>
          </view>
          <!-- Template Popover Button -->
          <view class="tpl-trigger" @click="showTemplateModal = true">
            <text class="tpl-trigger-text">{{ currentTemplateObj.shortName }}</text>
          </view>

          <input
            v-model="promptText"
            class="composer-input"
            :placeholder="
              workMode === 'pool'
                ? `描述想要的风格，AI 先为你初筛 ${poolSize} 张候选池再自由挑选...`
                : currentBackendSessionId
                ? '继续追问局部修改，例如：第2张换成夜景空镜...（点左上角＋可开新对话）'
                : '上传或选择主图后，描述想要的氛围与拼图需求...'
            "
            placeholder-style="color:#9aa1ae;font-size:14px"
            confirm-type="send"
            @confirm="handleSend"
          />

          <view
            class="send-btn"
            :class="{ disabled: isSending || !promptText.trim() }"
            @click="handleSend"
          >
            <text class="send-arrow">{{ isSending ? "…" : "↑" }}</text>
          </view>
        </view>
      </view>
    </view>

    <!-- Template Picker Modal (P2 Meitu-style Clean Wireframes) -->
    <view v-if="showTemplateModal" class="modal-mask" @click="showTemplateModal = false">
      <view class="modal-sheet" @click.stop>
        <view class="modal-header">
          <text class="modal-title">选择拼图模板</text>
          <text class="modal-close" @click="showTemplateModal = false">✕</text>
        </view>
        <text class="modal-subtitle">当前提供 3 款基础 3 图模板（1 张主图 + 2 张智能配图）</text>
        <view class="template-grid">
          <view
            v-for="tpl in templates"
            :key="tpl.id"
            class="template-card"
            :class="{ active: selectedLayout === tpl.id }"
            @click="selectTemplate(tpl.id)"
          >
            <view class="tpl-preview-box">
              <!-- Wireframe 1: 三联竖拼 -->
              <view v-if="tpl.id === 'vertical_strip'" class="big-wf col">
                <view class="big-wf-cell" />
                <view class="big-wf-cell hero"><text>主图</text></view>
                <view class="big-wf-cell" />
              </view>
              <!-- Wireframe 2: 上大下二 -->
              <view v-else-if="tpl.id === 'top_hero_bottom_two'" class="big-wf col">
                <view class="big-wf-cell hero f58"><text>主图</text></view>
                <view class="big-wf-row f42">
                  <view class="big-wf-cell" />
                  <view class="big-wf-cell" />
                </view>
              </view>
              <!-- Wireframe 3: 左大右二 -->
              <view v-else class="big-wf row">
                <view class="big-wf-cell hero f55"><text>主图</text></view>
                <view class="big-wf-col f45">
                  <view class="big-wf-cell" />
                  <view class="big-wf-cell" />
                </view>
              </view>
            </view>
            <text class="tpl-card-name">{{ tpl.name }}</text>
            <text class="tpl-card-ratio">{{ tpl.ratio }}</text>
          </view>
        </view>
      </view>
    </view>

    <!-- Indexed Album Picker Modal -->
    <view v-if="showAlbumModal" class="modal-mask" @click="showAlbumModal = false">
      <view class="modal-sheet album-sheet" @click.stop>
        <view class="modal-header">
          <text class="modal-title">我的相册（{{ albumPhotos.length }} 张可用）</text>
          <text class="modal-close" @click="showAlbumModal = false">✕</text>
        </view>

        <!-- Folder Switcher Bar -->
        <view class="folder-switcher">
          <view v-if="albumFolders.length" class="current-folder-row">
            <text class="current-folder-label">当前目录：</text>
            <text class="current-folder-path">{{ albumFolders.join(" ; ") }}</text>
          </view>
          <view class="folder-input-row">
            <input
              v-model="folderPathInput"
              class="folder-input"
              placeholder="粘贴本地照片文件夹路径，或点击右侧浏览..."
              placeholder-style="color:#9aa1ae;font-size:12px"
            />
            <view class="folder-btn" :class="{ disabled: isScanningFolder }" @click="browseLocalFolder">
              <text>📂 浏览</text>
            </view>
            <view
              class="folder-btn primary"
              :class="{ disabled: isScanningFolder }"
              @click="scanSelectedFolder"
            >
              <text>{{ isScanningFolder ? "扫描中..." : "载入相册" }}</text>
            </view>
          </view>
          <view class="folder-opts-row">
            <view
              class="folder-opt-pill"
              :class="{ active: scanReplaceExisting }"
              @click="scanReplaceExisting = true"
            >
              <text>替换当前相册</text>
            </view>
            <view
              class="folder-opt-pill"
              :class="{ active: !scanReplaceExisting }"
              @click="scanReplaceExisting = false"
            >
              <text>追加合并</text>
            </view>
            <view
              class="folder-opt-pill"
              :class="{ active: scanRecursive }"
              @click="scanRecursive = !scanRecursive"
            >
              <text>{{ scanRecursive ? "☑ 含子文件夹" : "☐ 含子文件夹" }}</text>
            </view>
          </view>
        </view>

        <scroll-view scroll-y class="album-grid-scroll">
          <view class="album-grid">
            <view
              v-for="item in albumPhotos"
              :key="item.photo_id"
              class="album-tile"
              :class="{ selected: selectedHero && selectedHero.photoId === item.photo_id }"
              @click="pickAlbumPhoto(item)"
            >
              <image :src="photoImageUrl(item.photo_id)" mode="aspectFill" class="album-img" />
              <view class="album-color-dot" :style="{ backgroundColor: item.dominant_hex }" />
            </view>
          </view>
        </scroll-view>
      </view>
    </view>

    <!-- Collage Fine-Tune Editor Modal (Rotate / Zoom / Crop Pan / Reorder / Borderless) -->
    <view v-if="showEditorModal" class="modal-mask" @click="showEditorModal = false">
      <view class="modal-sheet editor-sheet" @click.stop>
        <view class="modal-header">
          <text class="modal-title">编辑与微调成片</text>
          <text class="modal-close" @click="showEditorModal = false">✕</text>
        </view>
        <text class="modal-subtitle">点击左侧任意照片，即可单独旋转、缩放、上下/左右平移裁切，默认无缝拼接无白边</text>

        <view class="editor-layout">
          <!-- Left: Live Interactive Preview -->
          <view class="editor-preview-col">
            <view
              class="editor-canvas"
              :class="`ec-${editorState.layout}`"
              :style="{
                padding: `${editorState.padding}px`,
                gap: `${editorState.gap}px`
              }"
            >
              <!-- Vertical Strip Preview -->
              <template v-if="editorState.layout === 'vertical_strip'">
                <view
                  v-for="(tile, tIdx) in editorOrderedTiles"
                  :key="tile.photoId + '_' + tIdx"
                  class="ec-tile strip-tile"
                  :class="{ active: editorActivePhotoId === tile.photoId }"
                  @click="editorActivePhotoId = tile.photoId"
                >
                  <image
                    :src="photoImageUrl(tile.photoId)"
                    mode="aspectFill"
                    class="ec-img"
                    :style="getEditorImgStyle(tile.photoId)"
                  />
                  <view class="ec-badge">{{ tile.label }}</view>
                </view>
              </template>

              <!-- Top Hero Bottom Two Preview -->
              <template v-else-if="editorState.layout === 'top_hero_bottom_two'">
                <view
                  v-if="editorHeroTile"
                  class="ec-tile top-big-tile"
                  :class="{ active: editorActivePhotoId === editorHeroTile.photoId }"
                  @click="editorActivePhotoId = editorHeroTile.photoId"
                >
                  <image
                    :src="photoImageUrl(editorHeroTile.photoId)"
                    mode="aspectFill"
                    class="ec-img"
                    :style="getEditorImgStyle(editorHeroTile.photoId)"
                  />
                  <view class="ec-badge">主图</view>
                </view>
                <view class="ec-bot-row" :style="{ gap: `${editorState.gap}px` }">
                  <view
                    v-for="(tile, tIdx) in editorCompanionTiles.slice(0, 2)"
                    :key="tile.photoId + '_' + tIdx"
                    class="ec-tile bot-sub-tile"
                    :class="{ active: editorActivePhotoId === tile.photoId }"
                    @click="editorActivePhotoId = tile.photoId"
                  >
                    <image
                      :src="photoImageUrl(tile.photoId)"
                      mode="aspectFill"
                      class="ec-img"
                      :style="getEditorImgStyle(tile.photoId)"
                    />
                    <view class="ec-badge">{{ tile.label }}</view>
                  </view>
                </view>
              </template>

              <!-- Left Hero Right Two Preview -->
              <template v-else-if="editorState.layout === 'left_hero_right_two'">
                <view
                  v-if="editorHeroTile"
                  class="ec-tile left-big-tile"
                  :class="{ active: editorActivePhotoId === editorHeroTile.photoId }"
                  @click="editorActivePhotoId = editorHeroTile.photoId"
                >
                  <image
                    :src="photoImageUrl(editorHeroTile.photoId)"
                    mode="aspectFill"
                    class="ec-img"
                    :style="getEditorImgStyle(editorHeroTile.photoId)"
                  />
                  <view class="ec-badge">主图</view>
                </view>
                <view class="ec-right-col" :style="{ gap: `${editorState.gap}px` }">
                  <view
                    v-for="(tile, tIdx) in editorCompanionTiles.slice(0, 2)"
                    :key="tile.photoId + '_' + tIdx"
                    class="ec-tile right-sub-tile"
                    :class="{ active: editorActivePhotoId === tile.photoId }"
                    @click="editorActivePhotoId = tile.photoId"
                  >
                    <image
                      :src="photoImageUrl(tile.photoId)"
                      mode="aspectFill"
                      class="ec-img"
                      :style="getEditorImgStyle(tile.photoId)"
                    />
                    <view class="ec-badge">{{ tile.label }}</view>
                  </view>
                </view>
              </template>

              <!-- Square Grid Preview -->
              <template v-else>
                <view
                  v-for="(tile, tIdx) in editorAllTiles"
                  :key="tile.photoId + '_' + tIdx"
                  class="ec-tile grid-tile"
                  :class="{ active: editorActivePhotoId === tile.photoId }"
                  @click="editorActivePhotoId = tile.photoId"
                >
                  <image
                    :src="photoImageUrl(tile.photoId)"
                    mode="aspectFill"
                    class="ec-img"
                    :style="getEditorImgStyle(tile.photoId)"
                  />
                  <view class="ec-badge">{{ tile.label }}</view>
                </view>
              </template>
            </view>
          </view>

          <!-- Right: Fine-Tune Controls -->
          <view class="editor-controls-col">
            <!-- Tile Selector -->
            <view class="ctrl-group">
              <text class="ctrl-label">选择要微调的照片</text>
              <view class="ctrl-pills">
                <view
                  v-for="tile in editorAllTiles"
                  :key="tile.photoId"
                  class="ctrl-pill"
                  :class="{ active: editorActivePhotoId === tile.photoId }"
                  @click="editorActivePhotoId = tile.photoId"
                >
                  <text>{{ tile.label }}</text>
                </view>
                <view
                  v-if="editorState.selectedPhotoIds.length >= 2"
                  class="ctrl-pill swap"
                  @click="swapEditorCompanions"
                >
                  <text>⇄ 互换配图顺序</text>
                </view>
              </view>
            </view>

            <!-- Rotate -->
            <view v-if="activeTileAdj" class="ctrl-group">
              <view class="ctrl-row-head">
                <text class="ctrl-label">旋转角度</text>
                <text class="ctrl-val">{{ activeTileAdj.rotate }}°</text>
              </view>
              <view class="ctrl-pills">
                <view class="ctrl-pill" @click="rotateActiveTile(-90)"><text>↺ 左转 90°</text></view>
                <view class="ctrl-pill" @click="rotateActiveTile(90)"><text>↻ 右转 90°</text></view>
                <view class="ctrl-pill" @click="resetActiveTile"><text>重置此图</text></view>
              </view>
            </view>

            <!-- Zoom -->
            <view v-if="activeTileAdj" class="ctrl-group">
              <view class="ctrl-row-head">
                <text class="ctrl-label">缩放裁切</text>
                <text class="ctrl-val">{{ Number(activeTileAdj.zoom).toFixed(2) }}x</text>
              </view>
              <slider
                :value="Math.round(activeTileAdj.zoom * 100)"
                :min="100"
                :max="250"
                :step="5"
                activeColor="#9333ea"
                block-size="18"
                @change="(e) => setActiveTileField('zoom', Number(e.detail.value) / 100)"
                @changing="(e) => setActiveTileField('zoom', Number(e.detail.value) / 100)"
              />
            </view>

            <!-- Vertical Pan -->
            <view v-if="activeTileAdj" class="ctrl-group">
              <view class="ctrl-row-head">
                <text class="ctrl-label">上下裁切位置（防裁头）</text>
                <text class="ctrl-val">{{ Math.round(activeTileAdj.offset_y * 100) }}%</text>
              </view>
              <slider
                :value="Math.round(activeTileAdj.offset_y * 100)"
                :min="-100"
                :max="100"
                :step="5"
                activeColor="#9333ea"
                block-size="18"
                @change="(e) => setActiveTileField('offset_y', Number(e.detail.value) / 100)"
                @changing="(e) => setActiveTileField('offset_y', Number(e.detail.value) / 100)"
              />
            </view>

            <!-- Horizontal Pan -->
            <view v-if="activeTileAdj" class="ctrl-group">
              <view class="ctrl-row-head">
                <text class="ctrl-label">左右裁切位置</text>
                <text class="ctrl-val">{{ Math.round(activeTileAdj.offset_x * 100) }}%</text>
              </view>
              <slider
                :value="Math.round(activeTileAdj.offset_x * 100)"
                :min="-100"
                :max="100"
                :step="5"
                activeColor="#9333ea"
                block-size="18"
                @change="(e) => setActiveTileField('offset_x', Number(e.detail.value) / 100)"
                @changing="(e) => setActiveTileField('offset_x', Number(e.detail.value) / 100)"
              />
            </view>

            <!-- Layout & Border -->
            <view class="ctrl-group">
              <text class="ctrl-label">排版模板</text>
              <view class="ctrl-pills">
                <view
                  v-for="tpl in [...templates, { id: 'grid', shortName: '无缝方格' }]"
                  :key="tpl.id"
                  class="ctrl-pill"
                  :class="{ active: editorState.layout === tpl.id }"
                  @click="editorState.layout = tpl.id"
                >
                  <text>{{ tpl.shortName }}</text>
                </view>
              </view>
            </view>

            <view class="ctrl-group">
              <text class="ctrl-label">拼图间距</text>
              <view class="ctrl-pills">
                <view
                  class="ctrl-pill"
                  :class="{ active: editorState.gap === 0 && editorState.padding === 0 }"
                  @click="setEditorBorder(0, 0)"
                >
                  <text>无缝无白边</text>
                </view>
                <view
                  class="ctrl-pill"
                  :class="{ active: editorState.gap === 6 && editorState.padding === 0 }"
                  @click="setEditorBorder(0, 6)"
                >
                  <text>极细缝隙</text>
                </view>
                <view
                  class="ctrl-pill"
                  :class="{ active: editorState.padding === 16 }"
                  @click="setEditorBorder(16, 12)"
                >
                  <text>留白边框</text>
                </view>
              </view>
            </view>

            <view class="editor-submit-row">
              <view class="action-btn" @click="showEditorModal = false">
                <text>取消</text>
              </view>
              <view
                class="action-btn primary"
                :class="{ disabled: editorSaving }"
                @click="applyCollageEdits"
              >
                <text>{{ editorSaving ? "生成高清成片中..." : "✨ 应用并重新生成高清成片" }}</text>
              </view>
            </view>
          </view>
        </view>
      </view>
    </view>
  </view>
</template>

<script setup>
import { computed, nextTick, onMounted, ref } from "vue";

// Direct backend base URL (H5 dev proxy also forwards /api and /health)
const API_BASE = "http://127.0.0.1:8000";

const isStaticDemo =
  typeof window !== "undefined" &&
  (window.location.hostname.endsWith("github.io") ||
    window.location.search.includes("demo=1"));

const STATIC_DEMO_PHOTOS = [
  { photo_id: "hero_sunset_portrait.jpg", dominant_hex: "#d99162", taken_at: "2026-10-01T17:45:00", color_delta_e: 0.0, time_diff_hours: 0.0, strategy_tier: "strict_trip" },
  { photo_id: "trip_01_sea_sunset.jpg", dominant_hex: "#d58c5e", taken_at: "2026-10-01T17:20:00", color_delta_e: 2.8, time_diff_hours: 0.4, strategy_tier: "strict_trip" },
  { photo_id: "trip_02_warm_coffee.jpg", dominant_hex: "#ca855d", taken_at: "2026-10-01T15:45:00", color_delta_e: 5.1, time_diff_hours: 2.0, strategy_tier: "strict_trip" },
  { photo_id: "trip_03_beach_walk.jpg", dominant_hex: "#e09a6d", taken_at: "2026-10-01T18:03:00", color_delta_e: 4.3, time_diff_hours: 0.3, strategy_tier: "strict_trip" },
  { photo_id: "hist_01_autumn_leaves.jpg", dominant_hex: "#d08859", taken_at: "2026-09-21T17:45:00", color_delta_e: 6.4, time_diff_hours: 240.0, strategy_tier: "relaxed_vibe" },
  { photo_id: "hist_02_amber_window.jpg", dominant_hex: "#dd9866", taken_at: "2026-09-16T17:45:00", color_delta_e: 4.9, time_diff_hours: 360.0, strategy_tier: "relaxed_vibe" },
  { photo_id: "hist_03_golden_street.jpg", dominant_hex: "#cd8e64", taken_at: "2026-09-13T17:45:00", color_delta_e: 6.2, time_diff_hours: 432.0, strategy_tier: "relaxed_vibe" },
  { photo_id: "old_01_desert_dusk.jpg", dominant_hex: "#d79268", taken_at: "2026-08-02T17:45:00", color_delta_e: 3.7, time_diff_hours: 1440.0, strategy_tier: "cross_album" },
  { photo_id: "trip_05_neon_blue_night.jpg", dominant_hex: "#284498", taken_at: "2026-10-01T21:45:00", color_delta_e: 52.1, time_diff_hours: 4.0, strategy_tier: "cross_album_broad" },
  { photo_id: "trip_04_noon_cold_sky.jpg", dominant_hex: "#5597e2", taken_at: "2026-10-01T12:45:00", color_delta_e: 44.6, time_diff_hours: 5.0, strategy_tier: "cross_album_broad" },
  { photo_id: "hist_04_green_forest.jpg", dominant_hex: "#38904f", taken_at: "2026-09-19T17:45:00", color_delta_e: 48.2, time_diff_hours: 288.0, strategy_tier: "cross_album_broad" }
];

function demoCollageUrl(layout) {
  if (layout === "top_hero_bottom_two") return "./static/demo/demo_top_hero_bottom_two.jpg";
  if (layout === "left_hero_right_two") return "./static/demo/demo_left_hero_right_two.jpg";
  return "./static/demo/demo_vertical_strip.jpg";
}

const templates = [
  {
    id: "vertical_strip",
    name: "三联电影竖拼",
    shortName: "三联竖拼",
    ratio: "长图 · 3张",
    targetCount: 2,
    defaultPrompt: "找两张氛围与色调和谐的夜景风景配图，用电影感三联竖拼，人像放中间"
  },
  {
    id: "top_hero_bottom_two",
    name: "上大下二杂志卡",
    shortName: "上大下二",
    ratio: "3:4 · 3张",
    targetCount: 2,
    defaultPrompt: "主图放上方，下面配两张同色系细节与空镜，做成上大下二杂志拼图"
  },
  {
    id: "left_hero_right_two",
    name: "左大右二叙事卡",
    shortName: "左大右二",
    ratio: "4:3 · 3张",
    targetCount: 2,
    defaultPrompt: "左侧放人像主图，右侧上下配两张同氛围场景图，做成左大右二拼图"
  }
];

const quickCards = [
  {
    layout: "vertical_strip",
    ratio: "长图",
    title: "电影感三联竖拼",
    desc: "人像主图居中，上下自动配氛围空镜与夜景"
  },
  {
    layout: "top_hero_bottom_two",
    ratio: "3:4",
    title: "上大下二杂志卡",
    desc: "上方突出主体，下方双格细节呼应色调"
  },
  {
    layout: "left_hero_right_two",
    ratio: "4:3",
    title: "左大右二拼图",
    desc: "左侧人物大片，右侧双图构建旅行故事感"
  }
];

const NODE_LABELS = {
  analyze_hero: "解析主图 EXIF 与主色调",
  recall_candidates: "SigLIP 2 + Qdrant 三路混合召回",
  build_contact_sheet: "拼接 Contact Sheet 候选网格",
  vlm_rerank_and_grade: "VLM 审美精排与景别把关",
  relax_strategy: "自主反思并放宽策略重搜"
};

const POOL_SIZES = [10, 20, 30];
const TIER_LABELS = {
  strict_trip: "同行程",
  relaxed_vibe: "近期同调",
  cross_album: "跨相册",
  cross_album_broad: "全库扩展"
};

const sidebarCollapsed = ref(false);
const activeNav = ref("chat");
const workMode = ref("agent"); // "agent" | "pool"
const poolSize = ref(20); // 10 | 20 | 30
const searchQuery = ref("");
const showTemplateModal = ref(false);
const showAlbumModal = ref(false);
const showEditorModal = ref(false);
const editorSaving = ref(false);
const editorTargetMsg = ref(null);
const editorActivePhotoId = ref("");
const editorState = ref({
  heroPhotoId: "",
  selectedPhotoIds: [],
  layout: "vertical_strip",
  padding: 0,
  gap: 0,
  adjustments: {}
});

const healthInfo = ref({ status: "", usable_photos: 0, embedder: "", embedder_dim: 0 });
const albumPhotos = ref([]);
const albumFolders = ref([]);
const folderPathInput = ref("");
const scanReplaceExisting = ref(true);
const scanRecursive = ref(false);
const isScanningFolder = ref(false);
const selectedHero = ref(null);
const selectedLayout = ref("vertical_strip");
const promptText = ref("");
const scrollTop = ref(0);

const sessions = ref([]);
const activeSessionId = ref("");

const activeSession = computed(
  () => sessions.value.find((s) => s.id === activeSessionId.value) || null
);

const messages = computed(() => (activeSession.value ? activeSession.value.messages : []));

const currentBackendSessionId = computed(
  () => activeSession.value?.backendSessionId || ""
);

const isSending = computed(() => Boolean(activeSession.value?.sending));

const currentTemplateObj = computed(
  () => templates.find((t) => t.id === selectedLayout.value) || templates[0]
);

const editorHeroTile = computed(() =>
  editorState.value.heroPhotoId
    ? { photoId: editorState.value.heroPhotoId, label: "主图" }
    : null
);

const editorCompanionTiles = computed(() =>
  (editorState.value.selectedPhotoIds || []).map((pid, idx) => ({
    photoId: pid,
    label: `配图 #${idx + 1}`
  }))
);

const editorAllTiles = computed(() => {
  const list = [];
  if (editorHeroTile.value) list.push(editorHeroTile.value);
  return list.concat(editorCompanionTiles.value);
});

const editorOrderedTiles = computed(() => {
  const comps = editorCompanionTiles.value;
  if (editorState.value.layout === "vertical_strip" && comps.length === 2 && editorHeroTile.value) {
    return [comps[0], editorHeroTile.value, comps[1]];
  }
  return editorAllTiles.value;
});

const activeTileAdj = computed(() => {
  const pid = editorActivePhotoId.value;
  if (!pid) return null;
  if (!editorState.value.adjustments[pid]) {
    editorState.value.adjustments[pid] = { rotate: 0, zoom: 1.0, offset_x: 0.0, offset_y: 0.0 };
  }
  return editorState.value.adjustments[pid];
});

const filteredSessions = computed(() => {
  const q = searchQuery.value.trim().toLowerCase();
  if (!q) return sessions.value;
  return sessions.value.filter((s) => s.title.toLowerCase().includes(q));
});

function photoImageUrl(photoId) {
  if (isStaticDemo) {
    return `./static/demo/${encodeURIComponent(photoId)}`;
  }
  return `${API_BASE}/api/v1/album/photos/${encodeURIComponent(photoId)}/image`;
}

function getTemplateName(layoutId) {
  const found = templates.find((t) => t.id === layoutId);
  return found ? found.name : "智能排版";
}

function scrollToBottom() {
  nextTick(() => {
    scrollTop.value = scrollTop.value === 99999 ? 99998 : 99999;
  });
}

async function fetchHealth() {
  if (isStaticDemo) {
    healthInfo.value = {
      status: "ok",
      usable_photos: STATIC_DEMO_PHOTOS.length,
      embedder: "SigLIP 2 · Static Demo",
      embedder_dim: 768
    };
    return;
  }
  try {
    const res = await uni.request({ url: `${API_BASE}/health`, method: "GET" });
    if (res.statusCode === 200 && res.data) {
      healthInfo.value = res.data;
    }
  } catch {
    healthInfo.value = { status: "offline", usable_photos: 0, embedder: "", embedder_dim: 0 };
  }
}

async function fetchAlbumPhotos() {
  if (isStaticDemo) {
    albumPhotos.value = STATIC_DEMO_PHOTOS;
    albumFolders.value = ["static/demo (在线演示相册)"];
    if (!selectedHero.value) {
      selectedHero.value = {
        photoId: "hero_sunset_portrait.jpg",
        previewUrl: photoImageUrl("hero_sunset_portrait.jpg")
      };
    }
    return;
  }
  try {
    const res = await uni.request({
      url: `${API_BASE}/api/v1/album/photos?usable_only=true`,
      method: "GET"
    });
    if (res.statusCode === 200 && res.data && Array.isArray(res.data.photos)) {
      albumPhotos.value = res.data.photos;
      albumFolders.value = Array.isArray(res.data.folders) ? res.data.folders : [];
      if (!folderPathInput.value && albumFolders.value.length) {
        folderPathInput.value = albumFolders.value[0];
      }
    }
  } catch {
    uni.showToast({ title: "获取相册失败，请检查后端", icon: "none" });
  }
}

async function browseLocalFolder() {
  if (isStaticDemo) {
    uni.showToast({ title: "在线演示模式仅展示内置相册，本地运行可自由切换文件夹", icon: "none" });
    return;
  }
  if (isScanningFolder.value) return;
  try {
    const res = await uni.request({
      url: `${API_BASE}/api/v1/album/pick-folder`,
      method: "POST",
      timeout: 300000
    });
    if (res.statusCode === 200 && res.data?.folder_path) {
      folderPathInput.value = res.data.folder_path;
      await scanSelectedFolder();
    } else if (res.statusCode !== 200) {
      uni.showToast({ title: res.data?.detail || "请手动粘贴文件夹路径", icon: "none" });
    }
  } catch {
    uni.showToast({ title: "无法打开系统选择框，请手动粘贴路径", icon: "none" });
  }
}

async function scanSelectedFolder() {
  const path = folderPathInput.value.trim();
  if (!path) {
    uni.showToast({ title: "请先选择或输入照片文件夹路径", icon: "none" });
    return;
  }
  if (isScanningFolder.value) return;
  isScanningFolder.value = true;
  uni.showLoading({ title: "扫描并提取特征向量..." });
  try {
    const res = await uni.request({
      url: `${API_BASE}/api/v1/album/scan`,
      method: "POST",
      timeout: 300000,
      header: { "Content-Type": "application/json" },
      data: {
        folder_path: path,
        replace_existing: scanReplaceExisting.value,
        recursive: scanRecursive.value
      }
    });
    uni.hideLoading();
    if (res.statusCode !== 200 || !res.data) {
      uni.showToast({ title: res.data?.detail || `扫描失败 (HTTP ${res.statusCode})`, icon: "none" });
      return;
    }
    if (scanReplaceExisting.value) {
      selectedHero.value = null;
      activeSessionId.value = "";
    }
    await Promise.all([fetchAlbumPhotos(), fetchHealth()]);
    uni.showToast({
      title: `已载入 ${res.data.usable} 张可用照片`,
      icon: "success"
    });
  } catch (err) {
    uni.hideLoading();
    uni.showToast({
      title: err?.errMsg || "扫描请求失败，请检查后端日志或稍后重试",
      icon: "none"
    });
  } finally {
    isScanningFolder.value = false;
  }
}

function openAlbumModal() {
  showAlbumModal.value = true;
  fetchAlbumPhotos();
}

function setSelectedHeroAndMaybeDetach(newHero) {
  const prevHeroId = activeSession.value?.hero?.photoId;
  selectedHero.value = newHero;
  if (activeSession.value && prevHeroId && prevHeroId !== newHero.photoId) {
    activeSessionId.value = "";
    uni.showToast({ title: "已切换新主图，将开启新对话", icon: "none" });
  }
}

function pickAlbumPhoto(item) {
  setSelectedHeroAndMaybeDetach({
    photoId: item.photo_id,
    previewUrl: photoImageUrl(item.photo_id)
  });
  showAlbumModal.value = false;
}

function chooseAndUploadPhoto() {
  uni.chooseImage({
    count: 1,
    sizeType: ["compressed", "original"],
    sourceType: ["album", "camera"],
    success(chooseRes) {
      const filePath = chooseRes.tempFilePaths[0];
      uni.showLoading({ title: "上传并编码主图..." });
      uni.uploadFile({
        url: `${API_BASE}/api/v1/album/upload`,
        filePath,
        name: "file",
        success(uploadRes) {
          uni.hideLoading();
          try {
            const data = JSON.parse(uploadRes.data);
            if (uploadRes.statusCode === 200 && data.photo_id) {
              setSelectedHeroAndMaybeDetach({
                photoId: data.photo_id,
                previewUrl: data.preview_url || photoImageUrl(data.photo_id)
              });
              uni.showToast({ title: "主图上传成功", icon: "success" });
              fetchHealth();
            } else {
              uni.showToast({ title: data.detail || "上传失败", icon: "none" });
            }
          } catch {
            uni.showToast({ title: "上传解析失败", icon: "none" });
          }
        },
        fail() {
          uni.hideLoading();
          uni.showToast({ title: "连接后端失败", icon: "none" });
        }
      });
    }
  });
}

function selectTemplate(layoutId) {
  selectedLayout.value = layoutId;
  showTemplateModal.value = false;
}

function applyQuickCard(card) {
  selectedLayout.value = card.layout;
  const tpl = templates.find((t) => t.id === card.layout);
  if (tpl) {
    promptText.value = tpl.defaultPrompt;
  }
  if (!selectedHero.value) {
    openAlbumModal();
  }
}

function switchMode(mode) {
  activeNav.value = "chat";
  workMode.value = mode;
}

function startNewChat(mode) {
  activeNav.value = "chat";
  if (mode === "agent" || mode === "pool") {
    workMode.value = mode;
  }
  activeSessionId.value = "";
  promptText.value = "";
}

function createLocalSession(firstTitle, hero, layout, mode) {
  const localId = `chat_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
  const cleanTitle = firstTitle.replace(/^【\d+张候选池】/, "").trim();
  const sess = {
    id: localId,
    backendSessionId: "",
    title: cleanTitle.slice(0, 18) + (cleanTitle.length > 18 ? "..." : ""),
    hero: hero ? { ...hero } : null,
    layout,
    workMode: mode,
    sending: false,
    messages: []
  };
  sessions.value.unshift(sess);
  activeSessionId.value = localId;
  return sessions.value[0];
}

function switchSession(sid) {
  const found = sessions.value.find((s) => s.id === sid);
  if (!found) return;
  activeNav.value = "chat";
  activeSessionId.value = found.id;
  if (found.hero) selectedHero.value = { ...found.hero };
  if (found.layout) selectedLayout.value = found.layout;
  if (found.workMode) workMode.value = found.workMode;
  scrollToBottom();
}

function deleteSession(sid) {
  const idx = sessions.value.findIndex((s) => s.id === sid);
  if (idx < 0) return;
  sessions.value.splice(idx, 1);
  if (activeSessionId.value === sid) {
    const next = sessions.value[0];
    if (next) {
      switchSession(next.id);
    } else {
      activeSessionId.value = "";
    }
  }
}

function quickSwapSlot(slotNum) {
  promptText.value = `第${slotNum}张换成更简洁的夜景或氛围空镜`;
}

function openCollageEditor(msg) {
  const res = msg?.result;
  if (!res || !res.hero_photo_id || !res.selected_photos?.length) {
    uni.showToast({ title: "当前没有可编辑的成片", icon: "none" });
    return;
  }
  const heroId = res.hero_photo_id;
  const selIds = res.selected_photos.map((p) => p.photo_id);
  const existingAdj = msg.editorAdjustments ? JSON.parse(JSON.stringify(msg.editorAdjustments)) : {};
  for (const pid of [heroId, ...selIds]) {
    if (!existingAdj[pid]) {
      existingAdj[pid] = { rotate: 0, zoom: 1.0, offset_x: 0.0, offset_y: 0.0 };
    }
  }
  editorTargetMsg.value = msg;
  editorState.value = {
    heroPhotoId: heroId,
    selectedPhotoIds: selIds,
    layout: res.layout || selectedLayout.value || "vertical_strip",
    padding: typeof res.padding === "number" ? res.padding : 0,
    gap: typeof res.gap === "number" ? res.gap : 0,
    adjustments: existingAdj
  };
  editorActivePhotoId.value = heroId;
  showEditorModal.value = true;
}

function getEditorImgStyle(photoId) {
  const adj = editorState.value.adjustments[photoId] || {
    rotate: 0,
    zoom: 1.0,
    offset_x: 0.0,
    offset_y: 0.0
  };
  const posX = 50 + adj.offset_x * 50;
  const posY = 50 + adj.offset_y * 50;
  return {
    objectPosition: `${posX}% ${posY}%`,
    transform: `rotate(${adj.rotate}deg) scale(${adj.zoom})`
  };
}

function rotateActiveTile(delta) {
  if (!activeTileAdj.value) return;
  activeTileAdj.value.rotate = (activeTileAdj.value.rotate + delta + 360) % 360;
}

function setActiveTileField(field, val) {
  if (!activeTileAdj.value) return;
  activeTileAdj.value[field] = val;
}

function resetActiveTile() {
  if (!activeTileAdj.value) return;
  activeTileAdj.value.rotate = 0;
  activeTileAdj.value.zoom = 1.0;
  activeTileAdj.value.offset_x = 0.0;
  activeTileAdj.value.offset_y = 0.0;
}

function swapEditorCompanions() {
  const arr = editorState.value.selectedPhotoIds;
  if (arr.length < 2) return;
  const first = arr.shift();
  arr.push(first);
}

function setEditorBorder(padding, gap) {
  editorState.value.padding = padding;
  editorState.value.gap = gap;
}

async function applyCollageEdits() {
  if (editorSaving.value || !editorTargetMsg.value) return;
  if (isStaticDemo) {
    const target = editorTargetMsg.value;
    target.result = {
      ...target.result,
      layout: editorState.value.layout,
      padding: editorState.value.padding,
      gap: editorState.value.gap,
      moments_grid_url: demoCollageUrl(editorState.value.layout)
    };
    target.editorAdjustments = JSON.parse(JSON.stringify(editorState.value.adjustments));
    showEditorModal.value = false;
    uni.showToast({ title: "演示模式已切换模板（本地后端支持实时像素级裁切输出）", icon: "none" });
    return;
  }
  editorSaving.value = true;
  try {
    const res = await uni.request({
      url: `${API_BASE}/api/v1/agent/compose`,
      method: "POST",
      header: { "Content-Type": "application/json" },
      data: {
        hero_photo_id: editorState.value.heroPhotoId,
        selected_photo_ids: editorState.value.selectedPhotoIds,
        layout: editorState.value.layout,
        padding: editorState.value.padding,
        gap: editorState.value.gap,
        adjustments: editorState.value.adjustments
      }
    });
    if (res.statusCode !== 200 || !res.data) {
      throw new Error(res.data?.detail || `HTTP ${res.statusCode}`);
    }
    const target = editorTargetMsg.value;
    target.result = {
      ...target.result,
      ...res.data
    };
    target.editorAdjustments = JSON.parse(JSON.stringify(editorState.value.adjustments));
    showEditorModal.value = false;
    uni.showToast({ title: "成片已更新", icon: "success" });
  } catch (err) {
    uni.showToast({ title: err?.message || "重新生成失败", icon: "none" });
  } finally {
    editorSaving.value = false;
  }
}

function previewImage(url) {
  if (!url) return;
  uni.previewImage({ urls: [url], current: url });
}

function saveCollage(url) {
  if (!url) return;
  // #ifdef H5
  const a = document.createElement("a");
  a.href = url;
  a.download = url.split("/").pop() || "moments_collage.jpg";
  a.target = "_blank";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // #endif

  // #ifndef H5
  uni.downloadFile({
    url,
    success(res) {
      if (res.statusCode === 200) {
        uni.saveImageToPhotosAlbum({
          filePath: res.tempFilePath,
          success: () => uni.showToast({ title: "已保存到相册", icon: "success" }),
          fail: () => uni.showToast({ title: "请授权相册权限", icon: "none" })
        });
      }
    }
  });
  // #endif
}

function parseSseBlock(block, onEvent) {
  let evName = "";
  let dataStr = "";
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) evName = line.slice(6).trim();
    else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
  }
  if (!evName || !dataStr) return;
  try {
    onEvent(evName, JSON.parse(dataStr));
  } catch {
    // ignore malformed chunk
  }
}

async function postSseStream(url, payload, onEvent) {
  // Real-time ReadableStream SSE in H5 browsers
  if (typeof fetch === "function") {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const err = await resp.json();
        msg = err.detail || msg;
      } catch {
        // noop
      }
      throw new Error(msg);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";
      for (const blk of blocks) {
        if (blk.trim()) parseSseBlock(blk, onEvent);
      }
    }
    if (buffer.trim()) parseSseBlock(buffer, onEvent);
    return;
  }

  // Fallback for Mini Program (non-streaming uni.request)
  const res = await uni.request({
    url,
    method: "POST",
    header: { "Content-Type": "application/json" },
    data: payload,
    dataType: "text"
  });
  if (res.statusCode !== 200) {
    throw new Error(`HTTP ${res.statusCode}`);
  }
  const text = typeof res.data === "string" ? res.data : JSON.stringify(res.data);
  for (const blk of text.split(/\r?\n\r?\n/)) {
    if (blk.trim()) parseSseBlock(blk, onEvent);
  }
}

function getPoolPickOrder(msg, photoId) {
  if (!msg.poolPicked) return 0;
  const idx = msg.poolPicked.indexOf(photoId);
  return idx >= 0 ? idx + 1 : 0;
}

function togglePoolPick(msg, photoId) {
  if (!msg.poolPicked) msg.poolPicked = [];
  const idx = msg.poolPicked.indexOf(photoId);
  if (idx >= 0) {
    msg.poolPicked.splice(idx, 1);
    return;
  }
  if (msg.poolPicked.length >= 8) {
    uni.showToast({ title: "单次最多选择 8 张配图", icon: "none" });
    return;
  }
  msg.poolPicked.push(photoId);
}

async function fetchCandidatePoolIntoMsg(reactiveMsg, heroPhotoId, intent, size) {
  reactiveMsg.loading = true;
  reactiveMsg.error = "";
  reactiveMsg.steps = [`SigLIP 2 + Qdrant 正在筛选 ${size} 张候选池...`];
  if (isStaticDemo) {
    await new Promise((r) => setTimeout(r, 350));
    const list = STATIC_DEMO_PHOTOS.filter((p) => p.photo_id !== heroPhotoId)
      .slice(0, size)
      .map((p, idx) => ({ ...p, rank: idx + 1 }));
    reactiveMsg.pool = {
      hero_photo_id: heroPhotoId,
      user_intent: intent,
      requested_pool_size: size,
      actual_count: list.length,
      candidates: list
    };
    reactiveMsg.poolHeroId = heroPhotoId;
    reactiveMsg.poolIntent = intent;
    reactiveMsg.steps = [`[静态演示] 已从内置演示相册筛选 ${list.length} 张候选图，可自由勾选体验`];
    reactiveMsg.loading = false;
    scrollToBottom();
    return;
  }
  try {
    const res = await uni.request({
      url: `${API_BASE}/api/v1/agent/candidate-pool`,
      method: "POST",
      header: { "Content-Type": "application/json" },
      data: {
        hero_photo_id: heroPhotoId,
        user_intent: intent,
        pool_size: size,
        recall_mode: "hybrid_rrf",
        strategy_mode: "auto"
      }
    });
    if (res.statusCode !== 200 || !res.data) {
      throw new Error(res.data?.detail || `HTTP ${res.statusCode}`);
    }
    reactiveMsg.pool = res.data;
    reactiveMsg.poolHeroId = heroPhotoId;
    reactiveMsg.poolIntent = intent;
    // Keep any previously picked photos that still exist in the resized pool
    const validIds = new Set((res.data.candidates || []).map((c) => c.photo_id));
    reactiveMsg.poolPicked = (reactiveMsg.poolPicked || []).filter((id) => validIds.has(id));
    reactiveMsg.steps = [
      `已从相册智能初筛 ${res.data.actual_count} 张候选图（目标 ${size} 张），可自由勾选`
    ];
  } catch (err) {
    reactiveMsg.error = err?.message || "候选池生成失败，请确认后端 8000 端口已启动";
  } finally {
    reactiveMsg.loading = false;
    scrollToBottom();
  }
}

async function switchCardPoolSize(msg, newSize) {
  if (msg.loading || msg.pool?.requested_pool_size === newSize) return;
  poolSize.value = newSize;
  await fetchCandidatePoolIntoMsg(msg, msg.poolHeroId, msg.poolIntent || "", newSize);
}

async function openPoolFromResult(resultMsg) {
  const heroId = resultMsg.result?.hero_photo_id || selectedHero.value?.photoId;
  if (!heroId) {
    uni.showToast({ title: "未找到主图信息", icon: "none" });
    return;
  }
  const intent = promptText.value.trim() || resultMsg.poolIntent || "色调与氛围适配的配图";
  workMode.value = "pool";
  const targetSession =
    activeSession.value ||
    createLocalSession(intent, selectedHero.value, selectedLayout.value, "pool");
  targetSession.messages.push({
    role: "agent",
    loading: true,
    steps: [],
    result: null,
    pool: null,
    poolPicked: (resultMsg.result?.selected_photos || []).map((p) => p.photo_id),
    poolHeroId: heroId,
    poolIntent: intent,
    composing: false,
    error: ""
  });
  const reactivePoolMsg = targetSession.messages[targetSession.messages.length - 1];
  if (activeSessionId.value === targetSession.id) scrollToBottom();
  await fetchCandidatePoolIntoMsg(reactivePoolMsg, heroId, intent, poolSize.value);
}

async function composeFromPool(msg) {
  if (!msg.poolPicked || !msg.poolPicked.length || msg.composing) return;
  const targetSession =
    sessions.value.find((s) => s.messages.includes(msg)) || activeSession.value;
  if (isStaticDemo) {
    const pickedObjs = msg.poolPicked.map((pid, idx) => {
      const found = STATIC_DEMO_PHOTOS.find((p) => p.photo_id === pid) || {
        photo_id: pid,
        color_delta_e: 4.5
      };
      return { ...found, slot: idx + 1 };
    });
    if (targetSession) {
      targetSession.messages.push({
        role: "agent",
        loading: false,
        steps: [`[静态演示] 已按「${getTemplateName(selectedLayout.value)}」展示成片效果`],
        result: {
          hero_photo_id: msg.poolHeroId,
          layout: selectedLayout.value,
          selected_count: pickedObjs.length,
          selected_photos: pickedObjs,
          moments_grid_url: demoCollageUrl(selectedLayout.value),
          aesthetic_reason:
            "在线 GitHub Pages 为纯静态演示模式，展示了预渲染的无缝拼图样例；本地启动 FastAPI 后端即可对你的真实相册实时合成。"
        },
        poolIntent: msg.poolIntent || "",
        error: ""
      });
      if (activeSessionId.value === targetSession.id) scrollToBottom();
    }
    return;
  }
  msg.composing = true;
  try {
    const res = await uni.request({
      url: `${API_BASE}/api/v1/agent/compose`,
      method: "POST",
      header: { "Content-Type": "application/json" },
      data: {
        hero_photo_id: msg.poolHeroId,
        selected_photo_ids: msg.poolPicked,
        layout: selectedLayout.value,
        user_intent: msg.poolIntent || ""
      }
    });
    if (res.statusCode !== 200 || !res.data) {
      throw new Error(res.data?.detail || `HTTP ${res.statusCode}`);
    }
    if (targetSession) {
      targetSession.messages.push({
        role: "agent",
        loading: false,
        steps: [`已用你自选的 ${res.data.selected_count} 张照片合成成片`],
        result: res.data,
        poolIntent: msg.poolIntent || "",
        error: ""
      });
      if (activeSessionId.value === targetSession.id) scrollToBottom();
    }
  } catch (err) {
    uni.showToast({ title: err?.message || "合成拼图失败", icon: "none" });
  } finally {
    msg.composing = false;
  }
}

async function handleSend() {
  const text = promptText.value.trim();
  if (!text || isSending.value) return;

  const layout = selectedLayout.value;
  const heroSnapshot = selectedHero.value ? { ...selectedHero.value } : null;

  if (workMode.value === "pool") {
    if (!heroSnapshot) {
      uni.showToast({ title: "请先点左下角 ＋ 上传或 🖼 选择主图", icon: "none" });
      openAlbumModal();
      return;
    }
    const size = poolSize.value;
    promptText.value = "";

    const targetSession =
      activeSession.value &&
      (!activeSession.value.hero || activeSession.value.hero.photoId === heroSnapshot.photoId)
        ? activeSession.value
        : createLocalSession(text, heroSnapshot, layout, "pool");
    targetSession.hero = heroSnapshot;
    targetSession.layout = layout;
    targetSession.workMode = "pool";
    targetSession.sending = true;

    targetSession.messages.push({
      role: "user",
      text: `【${size}张候选池】${text}`,
      layout,
      isRefine: false,
      heroPreview: heroSnapshot.previewUrl
    });

    targetSession.messages.push({
      role: "agent",
      loading: true,
      steps: [],
      result: null,
      pool: null,
      poolPicked: [],
      poolHeroId: heroSnapshot.photoId,
      poolIntent: text,
      composing: false,
      error: ""
    });
    const reactivePoolMsg = targetSession.messages[targetSession.messages.length - 1];
    if (activeSessionId.value === targetSession.id) scrollToBottom();

    try {
      await fetchCandidatePoolIntoMsg(reactivePoolMsg, heroSnapshot.photoId, text, size);
    } finally {
      targetSession.sending = false;
    }
    return;
  }

  // AI 智能直出 / 多轮局部重选：若更换了主图则自动开启独立新对话
  const heroChanged =
    Boolean(activeSession.value?.hero?.photoId) &&
    Boolean(heroSnapshot?.photoId) &&
    activeSession.value.hero.photoId !== heroSnapshot.photoId;

  const isRefine = Boolean(activeSession.value?.backendSessionId) && !heroChanged;
  if (!isRefine && !heroSnapshot) {
    uni.showToast({ title: "请先点左下角 ＋ 上传或 🖼 选择主图", icon: "none" });
    openAlbumModal();
    return;
  }

  promptText.value = "";
  const targetSession = isRefine
    ? activeSession.value
    : createLocalSession(text, heroSnapshot, layout, "agent");
  targetSession.layout = layout;
  targetSession.workMode = "agent";
  targetSession.sending = true;

  targetSession.messages.push({
    role: "user",
    text,
    layout,
    isRefine,
    heroPreview: heroSnapshot ? heroSnapshot.previewUrl : targetSession.hero?.previewUrl || ""
  });

  targetSession.messages.push({
    role: "agent",
    loading: true,
    steps: [],
    result: null,
    poolIntent: text,
    error: ""
  });
  const reactiveAgentMsg = targetSession.messages[targetSession.messages.length - 1];
  if (activeSessionId.value === targetSession.id) scrollToBottom();

  if (isStaticDemo) {
    const demoSteps = isRefine
      ? [
          "SigLIP 2 + Qdrant 三路混合召回（局部重选，跳过主图分析）",
          "拼接 HERO + LOCKED 上下文与新候选网格",
          "VLM 审美精排与景别把关（已锁定 2 张）"
        ]
      : [
          "解析主图 EXIF 与主色调",
          "SigLIP 2 + Qdrant 三路混合召回（召回 10 张）",
          "拼接 Contact Sheet 候选网格",
          "VLM 审美精排与景别把关（已锁定 2 张）"
        ];
    for (const st of demoSteps) {
      await new Promise((r) => setTimeout(r, 260));
      reactiveAgentMsg.steps.push(st);
      if (activeSessionId.value === targetSession.id) scrollToBottom();
    }
    const demoSelected = isRefine
      ? [
          { ...STATIC_DEMO_PHOTOS[1], slot: 1 },
          { ...STATIC_DEMO_PHOTOS[3], slot: 2 }
        ]
      : [
          { ...STATIC_DEMO_PHOTOS[1], slot: 1 },
          { ...STATIC_DEMO_PHOTOS[2], slot: 2 }
        ];
    targetSession.backendSessionId = targetSession.backendSessionId || `demo_${Date.now()}`;
    reactiveAgentMsg.result = {
      session_id: targetSession.backendSessionId,
      hero_photo_id: heroSnapshot ? heroSnapshot.photoId : "hero_sunset_portrait.jpg",
      layout,
      selected_count: demoSelected.length,
      selected_photos: demoSelected,
      moments_grid_url: demoCollageUrl(layout),
      aesthetic_reason:
        "【GitHub Pages 静态演示】三张图保持统一暖金日落色板（ΔE < 6），形成「海景空镜 → 人像主图 → 暖调细节」的景别节奏。克隆仓库并在本地启动 FastAPI + Qdrant + VLM 即可接入你的真实相册。"
    };
    reactiveAgentMsg.loading = false;
    targetSession.sending = false;
    if (activeSessionId.value === targetSession.id) scrollToBottom();
    return;
  }

  const endpoint = isRefine
    ? `${API_BASE}/api/v1/agent/refine/stream`
    : `${API_BASE}/api/v1/agent/select/stream`;

  const body = isRefine
    ? {
        session_id: targetSession.backendSessionId,
        feedback: text,
        layout
      }
    : {
        hero_photo_id: heroSnapshot.photoId,
        user_intent: text,
        target_count: currentTemplateObj.value.targetCount || 2,
        recall_mode: "hybrid_rrf",
        layout
      };

  try {
    await postSseStream(endpoint, body, (evName, data) => {
      if (evName === "step") {
        const label = NODE_LABELS[data.node] || data.node;
        const suffix =
          data.node === "recall_candidates" && data.candidate_count
            ? `（召回 ${data.candidate_count} 张）`
            : data.node === "vlm_rerank_and_grade"
            ? `（已锁定 ${data.locked_count} 张）`
            : "";
        reactiveAgentMsg.steps.push(`${label}${suffix}`);
        if (activeSessionId.value === targetSession.id) scrollToBottom();
      } else if (evName === "result") {
        reactiveAgentMsg.result = data;
        if (data.session_id) {
          targetSession.backendSessionId = data.session_id;
        }
        if (activeSessionId.value === targetSession.id) scrollToBottom();
      } else if (evName === "error") {
        reactiveAgentMsg.error = data.message || "Agent 执行出错";
      }
    });
  } catch (err) {
    reactiveAgentMsg.error = err?.message || "网络请求失败，请确认后端 8000 端口已启动";
  } finally {
    reactiveAgentMsg.loading = false;
    targetSession.sending = false;
    if (activeSessionId.value === targetSession.id) scrollToBottom();
  }
}

onMounted(() => {
  fetchHealth();
  fetchAlbumPhotos();
});
</script>

<style scoped>
.app-shell {
  display: flex;
  width: 100vw;
  height: 100vh;
  background: #ffffff;
  overflow: hidden;
}

/* ===== Sidebar (P1 Valerio.ai light rail) ===== */
.sidebar {
  width: 256px;
  height: 100%;
  background: #fafafa;
  border-right: 1px solid #f0f0f4;
  display: flex;
  flex-direction: column;
  padding: 16px 14px;
  transition: width 0.2s ease;
  flex-shrink: 0;
}

.sidebar.collapsed {
  width: 64px;
  padding: 16px 10px;
}

.sidebar-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 16px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  cursor: pointer;
}

.brand-icon {
  width: 32px;
  height: 32px;
  border-radius: 10px;
  background: linear-gradient(135deg, #a855f7 0%, #e879f9 55%, #f9a8d4 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 4px 12px rgba(168, 85, 247, 0.25);
}

.brand-emoji {
  color: #ffffff;
  font-size: 16px;
  font-weight: 700;
}

.brand-name {
  font-size: 16px;
  font-weight: 700;
  color: #18181b;
  letter-spacing: -0.3px;
}

.collapse-btn {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #8b909a;
  cursor: pointer;
}

.collapse-btn:hover {
  background: #f0f0f5;
}

.sidebar-body {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.search-box {
  display: flex;
  align-items: center;
  gap: 8px;
  background: #ffffff;
  border: 1px solid #ececf2;
  border-radius: 999px;
  padding: 7px 12px;
  margin-bottom: 14px;
}

.search-icon {
  color: #9ca3af;
  font-size: 14px;
}

.search-input {
  flex: 1;
  font-size: 13px;
  color: #1f2329;
}

.nav-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.nav-item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 9px 10px;
  border-radius: 10px;
  color: #3f434a;
  font-size: 14px;
  cursor: pointer;
}

.nav-item:hover,
.nav-item.active {
  background: #f3e8ff;
  color: #7e22ce;
}

.nav-icon {
  font-size: 15px;
  width: 18px;
  text-align: center;
}

.nav-label {
  flex: 1;
  font-weight: 500;
}

.nav-badge {
  font-size: 11px;
  background: #ede9fe;
  color: #7c3aed;
  padding: 2px 7px;
  border-radius: 999px;
}

.divider {
  height: 1px;
  background: #efeff4;
  margin: 14px 0;
}

.section-caption {
  font-size: 11px;
  font-weight: 600;
  color: #a1a7b3;
  letter-spacing: 0.6px;
  margin-bottom: 8px;
  padding-left: 6px;
}

.recent-list {
  flex: 1;
  min-height: 0;
}

.recent-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  border-radius: 10px;
  background: #ffffff;
  border: 1px solid #f0f0f5;
  margin-bottom: 6px;
  cursor: pointer;
}

.recent-item.active {
  border-color: #d8b4fe;
  background: #faf5ff;
}

.recent-dot {
  color: #a855f7;
  font-size: 11px;
}

.recent-title {
  font-size: 13px;
  color: #374151;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.recent-empty {
  padding: 12px 8px;
  font-size: 12px;
  color: #a1a7b3;
}

.status-card {
  margin-top: 12px;
  padding: 14px;
  border-radius: 16px;
  background: linear-gradient(155deg, #f3e8ff 0%, #fce7f3 42%, #ffffff 100%);
  border: 1px solid #f1e4ff;
}

.status-card-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}

.status-title {
  font-size: 14px;
  font-weight: 700;
  color: #18181b;
}

.status-pill {
  font-size: 10px;
  font-weight: 700;
  color: #ffffff;
  background: #18181b;
  padding: 2px 6px;
  border-radius: 5px;
}

.status-desc {
  display: block;
  font-size: 11px;
  line-height: 1.45;
  color: #6b7280;
  margin-bottom: 10px;
}

.status-link {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 600;
  color: #18181b;
  cursor: pointer;
}

/* ===== Main Panel ===== */
.main-panel {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
  height: 100%;
  background: #ffffff;
}

.topbar {
  height: 60px;
  padding: 0 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-shrink: 0;
}

.topbar-left {
  display: flex;
  align-items: center;
  gap: 12px;
}

.mobile-menu-btn {
  width: 32px;
  height: 32px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #f5f5f7;
  cursor: pointer;
}

.model-pill {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 14px;
  border-radius: 999px;
  border: 1px solid #ececf2;
  background: #ffffff;
  cursor: pointer;
}

.model-pill-text {
  font-size: 13px;
  font-weight: 600;
  color: #27272a;
}

.model-pill-caret {
  font-size: 12px;
  color: #71717a;
}

.hitl-badge {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #7e22ce;
  background: #faf5ff;
  border: 1px solid #e9d5ff;
  padding: 4px 10px;
  border-radius: 999px;
}

.hitl-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #a855f7;
}

.user-profile {
  display: flex;
  align-items: center;
  gap: 10px;
}

.user-meta {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
}

.user-name {
  font-size: 13px;
  font-weight: 600;
  color: #18181b;
}

.user-sub {
  font-size: 11px;
  color: #9ca3af;
}

.user-avatar {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: linear-gradient(135deg, #c084fc, #f472b6);
  color: #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: 700;
}

/* ===== Welcome Screen (P1 faithful) ===== */
.chat-scroll {
  flex: 1;
  min-height: 0;
  padding: 0 24px;
}

.welcome-wrap {
  max-width: 760px;
  margin: 72px auto 24px;
}

.welcome-hero {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-bottom: 34px;
}

.welcome-gradient {
  font-size: 40px;
  font-weight: 700;
  letter-spacing: -0.8px;
  background: linear-gradient(90deg, #a855f7 0%, #d977d4 45%, #f4a5ae 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.welcome-sub {
  font-size: 30px;
  font-weight: 600;
  color: #c4c7ce;
  letter-spacing: -0.4px;
}

.quick-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
}

.quick-card {
  border-radius: 18px;
  padding: 18px;
  background: linear-gradient(180deg, #f5e8ff 0%, #fdf7ff 38%, #fafafa 100%);
  border: 1px solid #f1eaf8;
  display: flex;
  flex-direction: column;
  gap: 10px;
  cursor: pointer;
  transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

.quick-card:hover,
.quick-card.selected {
  transform: translateY(-2px);
  border-color: #c084fc;
  box-shadow: 0 8px 24px rgba(168, 85, 247, 0.12);
}

.quick-card-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.quick-icon-badge {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: linear-gradient(135deg, #9333ea 0%, #d946ef 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 7px;
}

.quick-tag {
  font-size: 11px;
  font-weight: 600;
  color: #9333ea;
  background: rgba(255, 255, 255, 0.85);
  padding: 2px 8px;
  border-radius: 999px;
}

.quick-title {
  font-size: 15px;
  font-weight: 700;
  color: #18181b;
}

.quick-desc {
  font-size: 12px;
  line-height: 1.5;
  color: #71717a;
}

/* Miniature pure-CSS wireframes inside quick cards */
.mini-wireframe {
  width: 22px;
  height: 22px;
}
.wf-col {
  display: flex;
  flex-direction: column;
  gap: 2px;
  width: 100%;
  height: 100%;
}
.wf-row {
  display: flex;
  flex-direction: row;
  gap: 2px;
  flex: 1;
  width: 100%;
}
.wf-row.full-h {
  height: 100%;
}
.wf-box {
  flex: 1;
  border-radius: 2px;
  background: rgba(255, 255, 255, 0.55);
}
.wf-box.hero {
  background: #ffffff;
}
.wf-box.top-big {
  flex: 1.4;
}
.wf-box.left-big {
  flex: 1.3;
}

/* ===== Messages Stream ===== */
.messages-container {
  max-width: 820px;
  margin: 12px auto 28px;
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.msg-row.user {
  display: flex;
  justify-content: flex-end;
}

.user-bubble {
  max-width: 72%;
  background: linear-gradient(135deg, #f5f3ff 0%, #fdf2f8 100%);
  border: 1px solid #ede9fe;
  border-radius: 18px 18px 4px 18px;
  padding: 12px 16px;
}

.bubble-hero-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}

.bubble-hero-thumb {
  width: 44px;
  height: 44px;
  border-radius: 10px;
  background: #e5e7eb;
}

.bubble-hero-info {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.bubble-tag {
  font-size: 11px;
  font-weight: 600;
  color: #7c3aed;
}

.bubble-tpl {
  font-size: 12px;
  color: #6b7280;
}

.bubble-text {
  font-size: 14px;
  line-height: 1.55;
  color: #18181b;
}

.agent-card {
  background: #ffffff;
  border: 1px solid #f0f0f5;
  border-radius: 20px;
  padding: 18px 20px;
  box-shadow: 0 4px 20px rgba(24, 24, 27, 0.03);
}

.agent-header {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}

.agent-avatar {
  width: 26px;
  height: 26px;
  border-radius: 8px;
  background: linear-gradient(135deg, #a855f7, #f472b6);
  color: #ffffff;
  font-size: 13px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.agent-title {
  font-size: 14px;
  font-weight: 700;
  color: #18181b;
}

.agent-status {
  font-size: 11px;
  padding: 2px 9px;
  border-radius: 999px;
  font-weight: 600;
}
.agent-status.running {
  background: #f3e8ff;
  color: #7e22ce;
}
.agent-status.done {
  background: #ecfdf5;
  color: #059669;
}
.agent-status.err {
  background: #fef2f2;
  color: #dc2626;
}

.steps-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
}

.step-chip {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #52525b;
  background: #f9f9fb;
  border: 1px solid #eeeef4;
  padding: 4px 10px;
  border-radius: 999px;
}

.step-dot {
  color: #a855f7;
  font-size: 8px;
}

.error-box {
  padding: 12px;
  border-radius: 12px;
  background: #fef2f2;
  color: #b91c1c;
  font-size: 13px;
}

.collage-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
  background: #fafafa;
  border-radius: 16px;
  padding: 16px;
  margin-bottom: 14px;
}

.collage-image {
  width: 100%;
  max-width: 420px;
  border-radius: 12px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
  cursor: zoom-in;
}

.collage-actions {
  display: flex;
  gap: 10px;
  margin-top: 14px;
}

.action-btn {
  padding: 8px 16px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  background: #ffffff;
  border: 1px solid #e4e4e7;
  color: #27272a;
  cursor: pointer;
}

.action-btn.primary {
  background: #18181b;
  border-color: #18181b;
  color: #ffffff;
}

.reason-box {
  background: #faf5ff;
  border-radius: 12px;
  padding: 12px 14px;
  margin-bottom: 14px;
}

.reason-label {
  display: block;
  font-size: 12px;
  font-weight: 700;
  color: #7e22ce;
  margin-bottom: 4px;
}

.reason-text {
  font-size: 13px;
  line-height: 1.6;
  color: #3f3f46;
}

.slots-title {
  display: block;
  font-size: 12px;
  color: #71717a;
  margin-bottom: 8px;
}

.slots-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.slot-card {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border-radius: 12px;
  background: #fafafa;
  border: 1px solid #ececf2;
  cursor: pointer;
}

.slot-card:hover {
  border-color: #c084fc;
  background: #faf5ff;
}

.slot-thumb {
  width: 40px;
  height: 40px;
  border-radius: 8px;
  background: #e5e7eb;
}

.slot-meta {
  display: flex;
  flex-direction: column;
}

.slot-num {
  font-size: 12px;
  font-weight: 700;
  color: #18181b;
}

.slot-score {
  font-size: 11px;
  color: #71717a;
}

.slot-swap-tag {
  font-size: 11px;
  font-weight: 600;
  color: #7e22ce;
  background: #f3e8ff;
  padding: 3px 8px;
  border-radius: 999px;
}

/* ===== Bottom Floating Pill Composer (P1 style) ===== */
.composer-area {
  padding: 10px 24px 22px;
  max-width: 820px;
  width: 100%;
  margin: 0 auto;
  flex-shrink: 0;
}

.attached-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
  flex-wrap: wrap;
}

.attached-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 4px 10px 4px 5px;
  border-radius: 999px;
  background: #faf5ff;
  border: 1px solid #e9d5ff;
}

.attached-thumb {
  width: 24px;
  height: 24px;
  border-radius: 50%;
}

.attached-name {
  font-size: 12px;
  color: #581c87;
  max-width: 180px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.attached-clear {
  font-size: 15px;
  color: #9333ea;
  padding: 0 4px;
  cursor: pointer;
}

.attached-tpl-row {
  display: flex;
  gap: 6px;
}

.tpl-mini-btn {
  font-size: 11px;
  padding: 4px 10px;
  border-radius: 999px;
  background: #f4f4f5;
  color: #52525b;
  cursor: pointer;
}

.tpl-mini-btn.active {
  background: linear-gradient(135deg, #a855f7, #ec4899);
  color: #ffffff;
  font-weight: 600;
}

.composer-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  background: #f5f5f7;
  border: 1px solid #ececf2;
  border-radius: 999px;
  padding: 7px 8px 7px 10px;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.03);
}

.icon-btn {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: #ffffff;
  border: 1px solid #e4e4e7;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  flex-shrink: 0;
}

.icon-btn:hover {
  border-color: #c084fc;
  background: #faf5ff;
}

.icon-glyph {
  font-size: 16px;
  color: #27272a;
}

.tpl-trigger {
  padding: 5px 10px;
  border-radius: 999px;
  background: #ffffff;
  border: 1px solid #e9d5ff;
  cursor: pointer;
  flex-shrink: 0;
}

.tpl-trigger-text {
  font-size: 12px;
  font-weight: 600;
  color: #7e22ce;
}

.composer-input {
  flex: 1;
  font-size: 14px;
  color: #18181b;
  padding: 4px 6px;
}

.send-btn {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background: #18181b;
  color: #ffffff;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  flex-shrink: 0;
}

.send-btn.disabled {
  background: #d4d4d8;
  cursor: not-allowed;
}

.send-arrow {
  font-size: 16px;
  font-weight: 700;
}

/* ===== Modals (P2 Template Picker & Album Picker) ===== */
.modal-mask {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.36);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 999;
  padding: 20px;
}

.modal-sheet {
  width: 100%;
  max-width: 560px;
  background: #ffffff;
  border-radius: 24px;
  padding: 22px 24px;
  box-shadow: 0 24px 60px rgba(15, 23, 42, 0.18);
}

.modal-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}

.modal-title {
  font-size: 17px;
  font-weight: 700;
  color: #18181b;
}

.modal-close {
  font-size: 16px;
  color: #71717a;
  padding: 4px 8px;
  cursor: pointer;
}

.modal-subtitle {
  display: block;
  font-size: 12px;
  color: #71717a;
  margin-bottom: 18px;
}

.template-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 14px;
}

.template-card {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 16px 12px;
  border-radius: 16px;
  border: 2px solid #f0f0f5;
  background: #fafafa;
  cursor: pointer;
}

.template-card.active {
  border-color: #a855f7;
  background: #faf5ff;
}

.tpl-preview-box {
  width: 78px;
  height: 98px;
  padding: 6px;
  border-radius: 12px;
  background: #ffffff;
  border: 1px solid #e4e4e7;
  margin-bottom: 10px;
}

.big-wf {
  width: 100%;
  height: 100%;
  display: flex;
  gap: 4px;
}
.big-wf.col {
  flex-direction: column;
}
.big-wf.row {
  flex-direction: row;
}
.big-wf-row {
  display: flex;
  flex-direction: row;
  gap: 4px;
  width: 100%;
}
.big-wf-col {
  display: flex;
  flex-direction: column;
  gap: 4px;
  height: 100%;
}
.big-wf-cell {
  flex: 1;
  border-radius: 5px;
  border: 1.5px solid #cbd5e1;
  background: #f8fafc;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 10px;
  color: #7e22ce;
  font-weight: 700;
}
.big-wf-cell.hero {
  border-color: #c084fc;
  background: linear-gradient(135deg, #f3e8ff, #fce7f3);
}
.f58 {
  flex: 1.4;
}
.f42 {
  flex: 1;
}
.f55 {
  flex: 1.25;
}
.f45 {
  flex: 1;
}

.tpl-card-name {
  font-size: 13px;
  font-weight: 700;
  color: #18181b;
}

.tpl-card-ratio {
  font-size: 11px;
  color: #71717a;
  margin-top: 2px;
}

/* Album Modal */
.album-sheet {
  max-width: 720px;
}

.folder-switcher {
  background: #fafafa;
  border: 1px solid #ececf2;
  border-radius: 14px;
  padding: 10px 12px;
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.current-folder-row {
  display: flex;
  align-items: center;
  gap: 4px;
  overflow: hidden;
}

.current-folder-label {
  font-size: 11px;
  font-weight: 700;
  color: #71717a;
  flex-shrink: 0;
}

.current-folder-path {
  font-size: 11px;
  color: #52525b;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.folder-input-row {
  display: flex;
  align-items: center;
  gap: 8px;
}

.folder-input {
  flex: 1;
  background: #ffffff;
  border: 1px solid #e4e4e7;
  border-radius: 10px;
  padding: 6px 10px;
  font-size: 12px;
  color: #18181b;
}

.folder-btn {
  padding: 6px 12px;
  border-radius: 10px;
  background: #ffffff;
  border: 1px solid #e4e4e7;
  font-size: 12px;
  font-weight: 600;
  color: #27272a;
  cursor: pointer;
  flex-shrink: 0;
}

.folder-btn.primary {
  background: linear-gradient(135deg, #9333ea, #ec4899);
  border-color: transparent;
  color: #ffffff;
}

.folder-btn.disabled {
  opacity: 0.5;
  pointer-events: none;
}

.folder-opts-row {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.folder-opt-pill {
  padding: 3px 10px;
  border-radius: 999px;
  background: #f4f4f5;
  color: #52525b;
  font-size: 11px;
  cursor: pointer;
}

.folder-opt-pill.active {
  background: #f3e8ff;
  color: #7e22ce;
  font-weight: 600;
}

.album-grid-scroll {
  max-height: 400px;
  margin-top: 10px;
}

.album-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
}

.album-tile {
  position: relative;
  aspect-ratio: 1 / 1;
  border-radius: 12px;
  overflow: hidden;
  border: 2px solid transparent;
  cursor: pointer;
}

.album-tile.selected {
  border-color: #a855f7;
}

.album-img {
  width: 100%;
  height: 100%;
  display: block;
}

.album-color-dot {
  position: absolute;
  right: 6px;
  bottom: 6px;
  width: 14px;
  height: 14px;
  border-radius: 50%;
  border: 2px solid #ffffff;
}

/* ===== Mode Switcher & Candidate Pool (10 / 20 / 30) ===== */
.new-chat-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 9px 12px;
  margin-bottom: 10px;
  border-radius: 12px;
  background: linear-gradient(135deg, #9333ea 0%, #d946ef 100%);
  color: #ffffff;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  box-shadow: 0 4px 12px rgba(147, 51, 234, 0.18);
}

.new-chat-btn:hover {
  opacity: 0.94;
}

.new-chat-plus {
  font-size: 15px;
  font-weight: 700;
}

.topbar-new-btn {
  padding: 4px 11px;
  border-radius: 999px;
  background: #faf5ff;
  border: 1px solid #e9d5ff;
  color: #7e22ce;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.topbar-new-btn:hover {
  background: #f3e8ff;
}

.recent-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.recent-dot.running {
  color: #9333ea;
}

.recent-del {
  margin-left: auto;
  padding: 0 4px;
  font-size: 14px;
  color: #a1a1aa;
  opacity: 0.7;
  cursor: pointer;
}

.recent-del:hover {
  color: #ef4444;
  opacity: 1;
}

.mode-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
  flex-wrap: wrap;
}

.mode-segment {
  display: inline-flex;
  background: #f4f4f6;
  border-radius: 999px;
  padding: 3px;
  gap: 4px;
}

.mode-seg-btn {
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 12px;
  color: #52525b;
  cursor: pointer;
}

.mode-seg-btn.active {
  background: #ffffff;
  color: #7e22ce;
  font-weight: 700;
  box-shadow: 0 2px 6px rgba(126, 34, 206, 0.12);
}

.pool-size-pills {
  display: flex;
  align-items: center;
  gap: 6px;
}

.pool-size-label {
  font-size: 12px;
  color: #71717a;
}

.pool-size-btn {
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  background: #f4f4f5;
  color: #52525b;
  cursor: pointer;
}

.pool-size-btn.active {
  background: linear-gradient(135deg, #a855f7, #ec4899);
  color: #ffffff;
  font-weight: 600;
}

.pool-body {
  margin-top: 12px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.pool-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.pool-meta-col {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.pool-heading {
  font-size: 14px;
  font-weight: 700;
  color: #18181b;
}

.pool-sub {
  font-size: 12px;
  color: #71717a;
}

.pool-grid {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 10px;
}

.pool-tile {
  position: relative;
  aspect-ratio: 1 / 1;
  border-radius: 12px;
  overflow: hidden;
  border: 2px solid transparent;
  background: #f4f4f5;
  cursor: pointer;
  transition: transform 0.12s ease, border-color 0.12s ease;
}

.pool-tile:hover {
  transform: translateY(-2px);
}

.pool-tile.picked {
  border-color: #a855f7;
  box-shadow: 0 0 0 2px rgba(168, 85, 247, 0.22);
}

.pool-img {
  width: 100%;
  height: 100%;
  display: block;
}

.pool-rank-badge {
  position: absolute;
  left: 6px;
  top: 6px;
  padding: 2px 6px;
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.72);
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
}

.pool-check-badge {
  position: absolute;
  right: 6px;
  top: 6px;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: linear-gradient(135deg, #9333ea, #ec4899);
  color: #ffffff;
  font-size: 12px;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 2px solid #ffffff;
}

.pool-zoom-btn {
  position: absolute;
  right: 6px;
  bottom: 26px;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.88);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
}

.pool-tile-footer {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  padding: 3px 6px;
  background: linear-gradient(180deg, rgba(15, 23, 42, 0) 0%, rgba(15, 23, 42, 0.76) 100%);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.pool-tier,
.pool-de {
  font-size: 10px;
  color: #f8fafc;
}

.pool-footer-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding-top: 10px;
  border-top: 1px solid #f0f0f5;
  flex-wrap: wrap;
}

.pool-footer-tip {
  font-size: 12px;
  color: #52525b;
}

.pool-footer-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.action-btn.disabled {
  opacity: 0.45;
  pointer-events: none;
}

/* ===== Collage Fine-Tune Editor Modal ===== */
.editor-sheet {
  max-width: 860px;
  max-height: 90vh;
  overflow-y: auto;
}

.editor-layout {
  display: grid;
  grid-template-columns: 320px 1fr;
  gap: 22px;
  align-items: start;
}

.editor-preview-col {
  display: flex;
  justify-content: center;
  background: #f4f4f6;
  border-radius: 16px;
  padding: 12px;
}

.editor-canvas {
  width: 100%;
  background: #ffffff;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  border-radius: 6px;
}

.editor-canvas.ec-vertical_strip {
  width: 260px;
}

.editor-canvas.ec-top_hero_bottom_two {
  width: 270px;
  aspect-ratio: 3 / 4;
}

.editor-canvas.ec-left_hero_right_two {
  width: 296px;
  aspect-ratio: 4 / 3;
  flex-direction: row;
}

.editor-canvas.ec-grid {
  width: 280px;
  display: grid;
  grid-template-columns: repeat(2, 1fr);
}

.ec-tile {
  position: relative;
  overflow: hidden;
  cursor: pointer;
  background: #e5e7eb;
  outline: 2px solid transparent;
  outline-offset: -2px;
}

.ec-tile.active {
  outline: 3px solid #a855f7;
  z-index: 2;
}

.strip-tile {
  width: 100%;
  aspect-ratio: 1080 / 640;
}

.top-big-tile {
  flex: 58;
  width: 100%;
}

.ec-bot-row {
  flex: 42;
  display: flex;
  flex-direction: row;
  width: 100%;
}

.bot-sub-tile {
  flex: 1;
  height: 100%;
}

.left-big-tile {
  flex: 55;
  height: 100%;
}

.ec-right-col {
  flex: 45;
  display: flex;
  flex-direction: column;
  height: 100%;
}

.right-sub-tile {
  flex: 1;
  width: 100%;
}

.grid-tile {
  aspect-ratio: 1 / 1;
}

.ec-img {
  width: 100%;
  height: 100%;
  display: block;
  object-fit: cover;
  transition: transform 0.12s ease;
}

.ec-badge {
  position: absolute;
  left: 6px;
  top: 6px;
  padding: 2px 7px;
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.72);
  color: #ffffff;
  font-size: 10px;
  font-weight: 700;
}

.editor-controls-col {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.ctrl-group {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.ctrl-row-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.ctrl-label {
  font-size: 12px;
  font-weight: 700;
  color: #27272a;
}

.ctrl-val {
  font-size: 12px;
  font-weight: 600;
  color: #7e22ce;
}

.ctrl-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.ctrl-pill {
  padding: 5px 11px;
  border-radius: 999px;
  background: #f4f4f5;
  color: #3f3f46;
  font-size: 12px;
  cursor: pointer;
}

.ctrl-pill.active {
  background: linear-gradient(135deg, #9333ea, #ec4899);
  color: #ffffff;
  font-weight: 600;
}

.ctrl-pill.swap {
  background: #faf5ff;
  color: #7e22ce;
  border: 1px solid #e9d5ff;
}

.editor-submit-row {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 8px;
  padding-top: 12px;
  border-top: 1px solid #f0f0f5;
}

@media (max-width: 768px) {
  .sidebar {
    display: none;
  }
  .quick-grid,
  .editor-layout {
    grid-template-columns: 1fr;
  }
  .welcome-gradient {
    font-size: 28px;
  }
  .welcome-sub {
    font-size: 20px;
  }
  .album-grid,
  .pool-grid {
    grid-template-columns: repeat(3, 1fr);
  }
}
</style>
