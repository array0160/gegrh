(() => {
  "use strict";

  const BUILD_ID = "v13.0.0";
  const app = document.getElementById("app");
  const params = new URLSearchParams(location.search);
  const mode = params.get("mode") || "home";
  const room = params.get("room") || "";

  /*
    官方 RVM TensorFlow.js branch 的模型位置。
    第一個使用 jsDelivr CDN；第二個作為備援。
    正式展覽若要完全自主管理，可把官方 model 資料夾放到
    ./model/，再把 "./model/model.json" 放到陣列第一個。
  */
  const RVM_MODEL_URLS = [
    "https://cdn.jsdelivr.net/gh/PeterL1n/RobustVideoMatting@tfjs/model/model.json",
    "https://raw.githubusercontent.com/PeterL1n/RobustVideoMatting/tfjs/model/model.json",
  ];

  const $ = (selector, root = document) =>
    root.querySelector(selector);

  function go(nextMode, extra = {}) {
    const query = new URLSearchParams({
      mode: nextMode,
      ...extra,
    });

    location.href = `${location.pathname}?${query.toString()}`;
  }

  function browserInfo() {
    const ua = navigator.userAgent || "";

    return {
      ua,
      isLine: /Line\/|LIFF/i.test(ua),
      secure: window.isSecureContext,
      mediaDevices: Boolean(navigator.mediaDevices),
      getUserMedia: Boolean(
        navigator.mediaDevices?.getUserMedia
      ),
      webgl2: Boolean(
        document
          .createElement("canvas")
          .getContext("webgl2")
      ),
    };
  }

  function formatError(error, title = "發生錯誤") {
    const info = browserInfo();

    return [
      title,
      `error.name: ${error?.name || "UnknownError"}`,
      `error.message: ${
        error?.message || String(error || "未知錯誤")
      }`,
      `secureContext: ${info.secure}`,
      `getUserMedia: ${info.getUserMedia}`,
      `WebGL2: ${info.webgl2}`,
      `URL: ${location.href}`,
      `userAgent: ${info.ua}`,
    ].join("\n");
  }

  function showError(
    error,
    target = "#errorBox",
    title = "發生錯誤"
  ) {
    console.error(title, error);

    const box = $(target);
    if (!box) return;

    box.textContent = formatError(error, title);
    box.classList.remove("hidden");
  }

  async function createPeer(options = undefined) {
    if (!window.Peer) {
      throw new Error(
        "PeerJS 尚未載入，請檢查網路或 CDN。"
      );
    }

    return new Promise((resolve, reject) => {
      const peer = new Peer(options);
      const timer = setTimeout(() => {
        peer.destroy();
        reject(new Error("PeerJS 連線逾時。"));
      }, 15000);

      peer.once("open", () => {
        clearTimeout(timer);
        resolve(peer);
      });

      peer.once("error", (error) => {
        clearTimeout(timer);
        reject(error);
      });
    });
  }

  function renderHome() {
    app.innerHTML = `
      <section class="page">
        <div class="panel">
          <h1>TimePortal</h1>
          <p>RVM 時間一致性人物去背</p>

          <div class="actions">
            <button class="primary" id="screenBtn">
              我是工作人員
            </button>
            <button id="mobileBtn">
              我是觀眾
            </button>
          </div>

          <p class="note">
            工作人員在大螢幕開啟。觀眾掃描 QR Code，
            手機只傳送正常相機影片；人物去背由大螢幕端的
            Robust Video Matting 執行。
          </p>

          <div class="debug-box">
build: ${BUILD_ID}
mobile: raw WebRTC camera
screen: RVM TensorFlow.js recurrent states
          </div>
        </div>
      </section>`;

    $("#screenBtn").onclick = () => go("screen");
    $("#mobileBtn").onclick = () => go("mobile");
  }

  async function renderScreen() {
    app.innerHTML = `
      <section class="screen-stage">
        <video
          id="remoteVideo"
          autoplay
          playsinline
          muted
        ></video>

        <canvas id="rvmCanvas"></canvas>

        <aside class="screen-overlay">
          <h2>掃描 QR Code</h2>
          <div id="qrCode"></div>

          <p class="room" id="roomText">
            正在建立房間…
          </p>

          <div class="status-pill" id="screenStatus">
            初始化…
          </div>

          <div class="quality-row">
            <label for="qualitySelect">
              RVM 處理解析度
            </label>
            <select id="qualitySelect">
              <option value="1280" selected>
                高清：最長邊 1280
              </option>
              <option value="960">
                標準：最長邊 960
              </option>
              <option value="640">
                相容：最長邊 640
              </option>
            </select>
          </div>

          <p class="build-label">
            程式版本：${BUILD_ID}
          </p>

          <div class="error-box hidden" id="errorBox"></div>
        </aside>
      </section>`;

    const status = $("#screenStatus");
    const roomText = $("#roomText");
    const qualitySelect = $("#qualitySelect");
    const remoteVideo = $("#remoteVideo");
    const outputCanvas = $("#rvmCanvas");
    const backgroundImage = new Image();
    backgroundImage.src = "./background.jpg";

    const backgroundCanvas =
      document.createElement("canvas");
    const backgroundCtx =
      backgroundCanvas.getContext("2d");

    let peer = null;
    let activeCall = null;
    let model = null;
    let modelPromise = null;
    let processing = false;
    let frameBusy = false;
    let lastVideoTime = -1;
    let mirrorInput = false;
    let recurrent = [];
    let downsampleTensor = null;
    let backgroundTensor = null;
    let cachedWidth = 0;
    let cachedHeight = 0;
    let frameCounter = 0;
    let lastFpsAt = performance.now();
    let displayedFps = 0;
    let inferenceMs = 0;

    function setStatus(lines) {
      status.textContent = Array.isArray(lines)
        ? lines.join("\n")
        : lines;
    }

    function disposeRecurrent() {
      if (recurrent.length) {
        window.tf?.dispose(recurrent);
      }

      recurrent = [];
    }

    function resetRvmState() {
      disposeRecurrent();

      if (!window.tf) return;

      recurrent = [
        tf.scalar(0),
        tf.scalar(0),
        tf.scalar(0),
        tf.scalar(0),
      ];

      lastVideoTime = -1;
    }

    function disposeCachedTensors() {
      backgroundTensor?.dispose();
      backgroundTensor = null;

      downsampleTensor?.dispose();
      downsampleTensor = null;

      cachedWidth = 0;
      cachedHeight = 0;
    }

    function drawBackgroundCover(width, height) {
      backgroundCanvas.width = width;
      backgroundCanvas.height = height;

      backgroundCtx.setTransform(1, 0, 0, 1, 0, 0);
      backgroundCtx.clearRect(0, 0, width, height);

      if (
        !backgroundImage.complete ||
        !backgroundImage.naturalWidth
      ) {
        backgroundCtx.fillStyle = "#262626";
        backgroundCtx.fillRect(0, 0, width, height);
        return;
      }

      const scale = Math.max(
        width / backgroundImage.naturalWidth,
        height / backgroundImage.naturalHeight
      );

      const drawWidth =
        backgroundImage.naturalWidth * scale;
      const drawHeight =
        backgroundImage.naturalHeight * scale;

      backgroundCtx.drawImage(
        backgroundImage,
        (width - drawWidth) / 2,
        (height - drawHeight) / 2,
        drawWidth,
        drawHeight
      );
    }

    function getTargetSize(
      sourceWidth,
      sourceHeight
    ) {
      const requestedMax = Number(
        qualitySelect.value || 1280
      );

      const scale = Math.min(
        1,
        requestedMax /
          Math.max(sourceWidth, sourceHeight)
      );

      /*
        RVM starter 使用 640×480。
        對齊 32 可避免部分動態圖形在縮放層出現尺寸問題。
      */
      const width = Math.max(
        320,
        Math.round((sourceWidth * scale) / 32) * 32
      );

      const height = Math.max(
        320,
        Math.round((sourceHeight * scale) / 32) * 32
      );

      return { width, height };
    }

    function getDownsampleRatio(width, height) {
      const longest = Math.max(width, height);

      if (longest >= 1600) return 0.25;
      if (longest >= 1000) return 0.375;
      return 0.5;
    }

    function ensureCachedTensors(width, height) {
      if (
        cachedWidth === width &&
        cachedHeight === height &&
        backgroundTensor &&
        downsampleTensor
      ) {
        return;
      }

      disposeCachedTensors();
      resetRvmState();

      cachedWidth = width;
      cachedHeight = height;

      drawBackgroundCover(width, height);

      backgroundTensor = tf.tidy(() =>
        tf.browser
          .fromPixels(backgroundCanvas)
          .toFloat()
          .div(255)
          .expandDims(0)
      );

      downsampleTensor = tf.scalar(
        getDownsampleRatio(width, height)
      );

      outputCanvas.width = width;
      outputCanvas.height = height;
    }

    async function loadRvmModel() {
      if (model) return model;
      if (modelPromise) return modelPromise;

      modelPromise = (async () => {
        if (!window.tf) {
          throw new Error(
            "TensorFlow.js 尚未載入。"
          );
        }

        setStatus("RVM：初始化 TensorFlow.js…");

        await tf.setBackend("webgl");
        await tf.ready();

        let lastError = null;

        for (const modelUrl of RVM_MODEL_URLS) {
          try {
            setStatus([
              "RVM：下載模型中…",
              modelUrl.includes("jsdelivr")
                ? "來源：jsDelivr"
                : "來源：GitHub Raw",
            ]);

            const loaded = await tf.loadGraphModel(
              modelUrl,
              {
                onProgress: (fraction) => {
                  setStatus(
                    `RVM：下載模型 ${Math.round(
                      fraction * 100
                    )}%`
                  );
                },
              }
            );

            model = loaded;
            resetRvmState();

            setStatus([
              "RVM：模型已載入",
              `TFJS backend：${tf.getBackend()}`,
              "等待手機連線…",
            ]);

            return model;
          } catch (error) {
            console.warn(
              "RVM model source failed:",
              modelUrl,
              error
            );
            lastError = error;
          }
        }

        throw lastError ||
          new Error("所有 RVM 模型來源皆載入失敗。");
      })();

      try {
        return await modelPromise;
      } catch (error) {
        modelPromise = null;
        throw error;
      }
    }

    async function processFrame() {
      if (
        !model ||
        remoteVideo.readyState < 2 ||
        !remoteVideo.videoWidth ||
        !remoteVideo.videoHeight
      ) {
        return;
      }

      const sourceWidth = remoteVideo.videoWidth;
      const sourceHeight = remoteVideo.videoHeight;
      const target = getTargetSize(
        sourceWidth,
        sourceHeight
      );

      ensureCachedTensors(
        target.width,
        target.height
      );

      const oldRecurrent = recurrent;
      const startedAt = performance.now();

      let src = null;
      let fgr = null;
      let pha = null;
      let r1o = null;
      let r2o = null;
      let r3o = null;
      let r4o = null;
      let composite = null;

      try {
        src = tf.tidy(() => {
          let frame = tf.browser
            .fromPixels(remoteVideo)
            .toFloat();

          if (
            frame.shape[0] !== target.height ||
            frame.shape[1] !== target.width
          ) {
            frame = tf.image.resizeBilinear(
              frame,
              [target.height, target.width],
              true
            );
          }

          frame = frame.div(255);

          if (mirrorInput) {
            frame = frame.reverse(1);
          }

          return frame.expandDims(0);
        });

        [
          fgr,
          pha,
          r1o,
          r2o,
          r3o,
          r4o,
        ] = await model.executeAsync(
          {
            src,
            r1i: oldRecurrent[0],
            r2i: oldRecurrent[1],
            r3i: oldRecurrent[2],
            r4i: oldRecurrent[3],
            downsample_ratio: downsampleTensor,
          },
          [
            "fgr",
            "pha",
            "r1o",
            "r2o",
            "r3o",
            "r4o",
          ]
        );

        /*
          官方 RVM 輸出：
          - fgr：模型估計的高清人物前景
          - pha：連續 Alpha
          - r1o~r4o：交給下一幀的時間記憶
        */
        composite = tf.tidy(() => {
          const inverseAlpha = tf.sub(1, pha);

          return fgr
            .mul(pha)
            .add(
              backgroundTensor.mul(inverseAlpha)
            )
            .squeeze(0)
            .clipByValue(0, 1);
        });

        await tf.browser.toPixels(
          composite,
          outputCanvas
        );

        recurrent = [r1o, r2o, r3o, r4o];
        r1o = r2o = r3o = r4o = null;

        inferenceMs =
          performance.now() - startedAt;

        frameCounter += 1;
        const now = performance.now();
        const elapsed = now - lastFpsAt;

        if (elapsed >= 1000) {
          displayedFps =
            (frameCounter * 1000) / elapsed;
          frameCounter = 0;
          lastFpsAt = now;
        }

        const track =
          remoteVideo.srcObject
            ?.getVideoTracks?.()[0];
        const settings =
          track?.getSettings?.() || {};

        setStatus([
          "連線：成功｜RVM 運作中",
          `手機影片：${sourceWidth}×${sourceHeight}`,
          `RVM 輸出：${target.width}×${target.height}`,
          `Track：${settings.width || "?"}×${
            settings.height || "?"
          }`,
          `推論：${inferenceMs.toFixed(0)} ms`,
          `輸出：約 ${displayedFps.toFixed(1)} FPS`,
          `TFJS：${tf.getBackend()}`,
        ]);
      } finally {
        tf.dispose([
          src,
          fgr,
          pha,
          composite,
          ...oldRecurrent,
          r1o,
          r2o,
          r3o,
          r4o,
        ].filter(Boolean));
      }
    }

    async function inferenceLoop() {
      if (processing) return;
      processing = true;

      try {
        await loadRvmModel();

        while (
          processing &&
          remoteVideo.srcObject
        ) {
          await tf.nextFrame();

          if (
            frameBusy ||
            remoteVideo.readyState < 2 ||
            remoteVideo.currentTime === lastVideoTime
          ) {
            continue;
          }

          frameBusy = true;
          lastVideoTime = remoteVideo.currentTime;

          try {
            await processFrame();
          } catch (error) {
            processing = false;
            showError(
              error,
              "#errorBox",
              "RVM 人物去背失敗"
            );
            setStatus("RVM：failed");
          } finally {
            frameBusy = false;
          }
        }
      } catch (error) {
        processing = false;
        showError(
          error,
          "#errorBox",
          "RVM 模型載入失敗"
        );
        setStatus("RVM 模型：failed");
      }
    }

    function stopInference() {
      processing = false;
      frameBusy = false;
      lastVideoTime = -1;
      disposeRecurrent();
      disposeCachedTensors();

      const ctx = outputCanvas.getContext("2d");
      ctx?.clearRect(
        0,
        0,
        outputCanvas.width,
        outputCanvas.height
      );
    }

    qualitySelect.addEventListener(
      "change",
      () => {
        disposeCachedTensors();
        resetRvmState();
      }
    );

    try {
      setStatus("連線：建立 PeerJS 房間…");
      peer = await createPeer();

      const roomId = peer.id;
      roomText.textContent = `Room: ${roomId}`;

      const mobileUrl = new URL(location.href);
      mobileUrl.search = new URLSearchParams({
        mode: "mobile",
        room: roomId,
        build: BUILD_ID,
      }).toString();

      if (!window.QRCode) {
        throw new Error(
          "QR Code 函式庫尚未載入。"
        );
      }

      const qrTarget = $("#qrCode");
      qrTarget.innerHTML = "";

      new QRCode(qrTarget, {
        text: mobileUrl.toString(),
        width: 260,
        height: 260,
        colorDark: "#000000",
        colorLight: "#ffffff",
        correctLevel: QRCode.CorrectLevel.M,
      });

      setStatus([
        "連線：等待手機",
        "RVM：背景載入中…",
      ]);

      /*
        在等待手機時先載入 RVM 模型，
        避免觀眾連線後才開始下載。
      */
      void loadRvmModel().catch((error) => {
        showError(
          error,
          "#errorBox",
          "RVM 模型預載失敗"
        );
      });

      peer.on("call", (call) => {
        activeCall?.close();
        activeCall = call;

        mirrorInput =
          call.metadata?.facingMode === "user";

        setStatus("連線：接收手機原始影片…");
        call.answer();

        call.on("stream", async (stream) => {
          stopInference();

          remoteVideo.srcObject = stream;

          try {
            await remoteVideo.play();
            resetRvmState();
            setStatus(
              "連線：成功，正在啟動 RVM…"
            );
            void inferenceLoop();
          } catch (error) {
            showError(
              error,
              "#errorBox",
              "大螢幕無法播放手機影片"
            );
          }
        });

        call.on("close", () => {
          stopInference();
          remoteVideo.srcObject = null;
          setStatus("連線：手機已離線");
        });

        call.on("error", (error) => {
          stopInference();
          showError(
            error,
            "#errorBox",
            "WebRTC 通話錯誤"
          );
          setStatus("連線：failed");
        });
      });

      peer.on("disconnected", () => {
        setStatus("PeerJS：重新連接…");

        try {
          peer.reconnect();
        } catch (error) {
          showError(
            error,
            "#errorBox",
            "PeerJS 重新連線失敗"
          );
        }
      });

      peer.on("error", (error) => {
        showError(
          error,
          "#errorBox",
          "PeerJS 錯誤"
        );
      });
    } catch (error) {
      setStatus("初始化：failed");
      showError(
        error,
        "#errorBox",
        "大螢幕初始化失敗"
      );
    }

    window.addEventListener(
      "beforeunload",
      () => {
        stopInference();
        activeCall?.close();
        peer?.destroy();
        model?.dispose?.();
        backgroundTensor?.dispose();
        downsampleTensor?.dispose();
      }
    );
  }

  function renderMobile() {
    const info = browserInfo();

    app.innerHTML = `
      <section class="mobile-stage">
        <video
          id="cameraVideo"
          autoplay
          playsinline
          muted
        ></video>

        <div class="mobile-shade"></div>

        <div class="mobile-toolbar">
          <button id="switchBtn" disabled>
            切換前／後鏡頭
          </button>

          <div class="mobile-status" id="mobileStatus">
            尚未開啟相機
          </div>
        </div>

        <section id="startLayer">
          <div class="panel">
            <h2>手機相機</h2>

            <p>
              手機只傳送正常相機影片，不在手機執行人物去背。
              人物去背與時間穩定由大螢幕端 RVM 執行。
            </p>

            <div class="actions">
              <button
                class="primary"
                id="startBtn"
                type="button"
              >
                開啟相機
              </button>
            </div>

            <p
              class="start-status"
              id="startStatus"
            >
              等待按下「開啟相機」
            </p>

            ${
              info.isLine
                ? `
                  <div class="warning">
                    偵測到 LINE 內建瀏覽器。
                    請改用系統 Chrome、Samsung Internet
                    或 Safari。
                  </div>`
                : ""
            }

            <div
              class="error-box hidden"
              id="errorBox"
            ></div>

            <div class="debug-box">
build: ${BUILD_ID}
secureContext: ${info.secure}
getUserMedia: ${info.getUserMedia}
room: ${room || "(未指定)"}
mobile processing: none
            </div>
          </div>
        </section>
      </section>`;

    const video = $("#cameraVideo");
    const startLayer = $("#startLayer");
    const startBtn = $("#startBtn");
    const switchBtn = $("#switchBtn");
    const status = $("#mobileStatus");
    const startStatus = $("#startStatus");

    let stream = null;
    let peer = null;
    let call = null;
    let facingMode = "user";
    let starting = false;
    let orientationTimer = null;

    function setStatus(message) {
      status.textContent = message;
      startStatus.textContent = message;
    }

    function updatePreviewMirror() {
      video.classList.toggle(
        "selfie",
        facingMode === "user"
      );
    }

    async function acquireCamera() {
      if (!window.isSecureContext) {
        const error = new Error(
          "相機必須使用 HTTPS 或 localhost。"
        );
        error.name = "SecurityError";
        throw error;
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        const error = new Error(
          "此瀏覽器不支援 getUserMedia。"
        );
        error.name = "NotSupportedError";
        throw error;
      }

      /*
        觀眾裝置不固定：
        只提出理想值，不要求固定手機型號。
        不支援時會自動退回較寬鬆的設定。
      */
      const preferred = {
        audio: false,
        video: {
          facingMode: {
            ideal: facingMode,
          },
          width: {
            ideal: 1280,
          },
          height: {
            ideal: 720,
          },
          frameRate: {
            ideal: 30,
            max: 30,
          },
        },
      };

      try {
        return await navigator.mediaDevices.getUserMedia(
          preferred
        );
      } catch (firstError) {
        console.warn(
          "Preferred camera constraints failed.",
          firstError
        );

        return navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: {
              ideal: facingMode,
            },
          },
        });
      }
    }

    async function ensurePeer() {
      if (peer && !peer.destroyed) {
        return peer;
      }

      peer = await createPeer();

      peer.on("error", (error) => {
        showError(
          error,
          "#errorBox",
          "手機 PeerJS 錯誤"
        );
      });

      return peer;
    }

    async function callScreen() {
      if (!room) {
        setStatus(
          "相機已開啟；網址沒有大螢幕房間"
        );
        return;
      }

      await ensurePeer();

      call?.close();

      call = peer.call(room, stream, {
        metadata: {
          facingMode,
          build: BUILD_ID,
        },
      });

      if (!call) {
        throw new Error(
          "無法建立手機到大螢幕的 WebRTC 通話。"
        );
      }

      call.on("close", () => {
        setStatus("大螢幕已離線");
      });

      call.on("error", (error) => {
        showError(
          error,
          "#errorBox",
          "手機 WebRTC 通話錯誤"
        );
        setStatus("連線：failed");
      });

      const track =
        stream.getVideoTracks()[0];
      const settings =
        track?.getSettings?.() || {};

      setStatus(
        `連線：影片已送出 ${settings.width || "?"}×${
          settings.height || "?"
        }`
      );
    }

    async function startOrRestartCamera({
      hideLayer = true,
    } = {}) {
      if (starting) return;
      starting = true;

      startBtn.disabled = true;
      setStatus("正在取得相機…");

      try {
        call?.close();
        stream
          ?.getTracks()
          .forEach((track) => track.stop());

        stream = await acquireCamera();
        video.srcObject = stream;
        updatePreviewMirror();

        await video.play();
        await callScreen();

        switchBtn.disabled = false;

        if (hideLayer) {
          startLayer.classList.add("hidden");
        }
      } finally {
        starting = false;
        startBtn.disabled = false;
      }
    }

    startBtn.addEventListener(
      "click",
      async (event) => {
        event.preventDefault();
        startBtn.textContent = "啟動中…";

        try {
          await startOrRestartCamera();
        } catch (error) {
          showError(
            error,
            "#errorBox",
            "手機相機啟動失敗"
          );
          setStatus("相機：failed");
          startBtn.textContent =
            "重新開啟相機";
        }
      }
    );

    switchBtn.addEventListener(
      "click",
      async (event) => {
        event.preventDefault();
        switchBtn.disabled = true;

        facingMode =
          facingMode === "user"
            ? "environment"
            : "user";

        try {
          await startOrRestartCamera({
            hideLayer: false,
          });
        } catch (error) {
          showError(
            error,
            "#errorBox",
            "切換鏡頭失敗"
          );
        } finally {
          switchBtn.disabled = false;
        }
      }
    );

    function scheduleOrientationRestart() {
      if (!stream) return;

      clearTimeout(orientationTimer);
      setStatus(
        "偵測到手機轉向，正在重新取得相機串流…"
      );

      orientationTimer = setTimeout(
        async () => {
          try {
            await startOrRestartCamera({
              hideLayer: false,
            });
          } catch (error) {
            showError(
              error,
              "#errorBox",
              "手機轉向後重新取得相機失敗"
            );
          }
        },
        500
      );
    }

    window.addEventListener(
      "orientationchange",
      scheduleOrientationRestart
    );

    screen.orientation?.addEventListener?.(
      "change",
      scheduleOrientationRestart
    );

    window.addEventListener(
      "beforeunload",
      () => {
        call?.close();
        peer?.destroy();
        stream
          ?.getTracks()
          .forEach((track) => track.stop());
      }
    );
  }

  window.addEventListener("error", (event) => {
    console.error(
      "Unhandled window error",
      event.error || event.message
    );

    if (event.error) {
      showError(
        event.error,
        "#errorBox",
        "未捕捉的 JavaScript 錯誤"
      );
    }
  });

  window.addEventListener(
    "unhandledrejection",
    (event) => {
      console.error(
        "Unhandled promise rejection",
        event.reason
      );

      showError(
        event.reason,
        "#errorBox",
        "未捕捉的 Promise 錯誤"
      );
    }
  );

  if (mode === "screen") {
    void renderScreen();
  } else if (mode === "mobile") {
    renderMobile();
  } else {
    renderHome();
  }
})();
