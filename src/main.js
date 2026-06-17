import './style.css'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import * as Tone from 'tone'

const ROOT_NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
const CHORD_QUALITIES = ['maj', 'min', '7th']
const PINCH_THRESHOLD = 0.08

let handLandmarker
let video
let videoCanvas
let videoCtx
let overlayCanvas
let overlayCtx
let detectedHands = []
let lastVideoTime = -1
let coverTransform = { drawW: 0, drawH: 0, offsetX: 0, offsetY: 0 }

let selectedRootNote = null
let selectedChordQuality = null
let lastLoggedRoot = null
let lastLoggedChordQuality = null

let hand1Pos = null
let hand2Pos = null
let hand1Landmarks = null
let hand2Landmarks = null
let isPinching = false
let currentNotes = []
let synth = null

const grid = {
  x: 0,
  y: 0,
  width: 0,
  height: 0,
  cellWidth: 0,
  cellHeight: 0,
  cols: 12,
  rows: 3,
  padding: 60,
  headerHeight: 35,
  labelWidth: 80,
  bgX: 0,
  bgY: 0,
  bgWidth: 0,
  bgHeight: 0,
}

const ui = {
  root: document.getElementById('status-root'),
  chord: document.getElementById('status-chord'),
  position: document.getElementById('status-position'),
  snap: document.getElementById('snap'),
}

function initSynth() {
  const reverb = new Tone.Reverb({
    decay: 2.5,
  }).toDestination()

  synth = new Tone.PolySynth(Tone.Synth, {
    oscillator: { type: 'triangle' },
    envelope: {
      attack: 0.02,
      decay: 0.1,
      sustain: 0.8,
      release: 1.2,
    },
  }).connect(reverb)
  synth.volume.value = Tone.gainToDb(2)
}

async function initHandLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm',
  )

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    },
    runningMode: 'VIDEO',
    numHands: 2,
  })

  console.log('Hand landmarker ready')
}

function updateLayout() {
  const w = window.innerWidth
  const h = window.innerHeight

  overlayCanvas.width = w
  overlayCanvas.height = h

  if (video.videoWidth && video.videoHeight) {
    updateCoverTransform(w, h)
  }

  grid.padding = Math.min(w, h) * 0.06
  grid.headerHeight = 35
  grid.labelWidth = 80
  const controlBarReserve = 100

  const panelWidth = w * 0.6
  const cellsAreaWidth = panelWidth - grid.labelWidth - grid.padding * 2
  const maxPanelHeight = h - controlBarReserve - grid.padding * 2

  const cellSizeFromWidth = cellsAreaWidth / grid.cols
  const cellSizeFromHeight = (maxPanelHeight - grid.headerHeight - grid.padding) / grid.rows
  const cellSize = Math.min(cellSizeFromWidth, cellSizeFromHeight)

  grid.cellWidth = cellSize
  grid.cellHeight = cellSize
  grid.width = cellSize * grid.cols
  grid.height = cellSize * grid.rows

  grid.bgWidth = grid.labelWidth + grid.width + grid.padding
  grid.bgHeight = grid.headerHeight + grid.height + grid.padding
  grid.bgX = grid.padding
  grid.bgY = (h - grid.bgHeight - controlBarReserve) / 2

  grid.x = grid.bgX + grid.labelWidth
  grid.y = grid.bgY + grid.headerHeight
}

function updateCoverTransform(viewW, viewH) {
  const videoW = video.videoWidth
  const videoH = video.videoHeight
  const videoAspect = videoW / videoH
  const viewAspect = viewW / viewH

  if (videoAspect > viewAspect) {
    coverTransform.drawH = viewH
    coverTransform.drawW = viewH * videoAspect
    coverTransform.offsetX = (viewW - coverTransform.drawW) / 2
    coverTransform.offsetY = 0
  } else {
    coverTransform.drawW = viewW
    coverTransform.drawH = viewW / videoAspect
    coverTransform.offsetX = 0
    coverTransform.offsetY = (viewH - coverTransform.drawH) / 2
  }
}

function landmarkToScreen(landmark) {
  const { drawW, drawH, offsetX, offsetY } = coverTransform
  return {
    x: offsetX + (1 - landmark.x) * drawW,
    y: offsetY + landmark.y * drawH,
  }
}

function getIndexTipPosition(landmarks) {
  return landmarkToScreen(landmarks[8])
}

function getThumbTipPosition(landmarks) {
  return landmarkToScreen(landmarks[4])
}

function calculateDistance(p1, p2) {
  const dx = p2.x - p1.x
  const dy = p2.y - p1.y
  return Math.sqrt(dx * dx + dy * dy)
}

function detectPinch(landmarks) {
  const thumbTip = landmarks[4]
  const indexTip = landmarks[8]
  const dx = thumbTip.x - indexTip.x
  const dy = thumbTip.y - indexTip.y
  const distance = Math.sqrt(dx * dx + dy * dy)
  return distance < PINCH_THRESHOLD
}

function getChordNotes(rootNote, quality) {
  const noteIndex = ROOT_NOTES.indexOf(rootNote)
  const baseOctave = 3

  const intervals = {
    maj: [0, 4, 7],
    min: [0, 3, 7],
    '7th': [0, 4, 7, 10],
  }

  const semitones = intervals[quality] || intervals.maj
  const notes = semitones.map((semitone) => {
    const noteNum = (noteIndex + semitone) % 12
    return ROOT_NOTES[noteNum] + baseOctave
  })

  return notes
}

function normalizeGridPosition(point) {
  const relX = point.x - grid.x
  const relY = point.y - grid.y

  const normX = Math.max(0, Math.min(1, relX / grid.width))
  const normY = Math.max(0, Math.min(1, relY / grid.height))

  return { x: normX, y: normY }
}

function getGridCell(normPos) {
  if (normPos.x < 0 || normPos.x > 1 || normPos.y < 0 || normPos.y > 1) {
    return { col: null, row: null }
  }

  const col = Math.floor(normPos.x * grid.cols)
  const row = Math.floor(normPos.y * grid.rows)

  return {
    col: col >= grid.cols ? grid.cols - 1 : col,
    row: row >= grid.rows ? grid.rows - 1 : row,
  }
}

function isPointInGrid(point) {
  return (
    point.x >= grid.x &&
    point.x <= grid.x + grid.width &&
    point.y >= grid.y &&
    point.y <= grid.y + grid.height
  )
}

function stopAllNotes() {
  if (synth) {
    currentNotes.forEach((note) => {
      synth.triggerRelease(note)
    })
    currentNotes = []
  }
}

function playChord(rootNote, quality) {
  stopAllNotes()
  if (rootNote && quality && synth) {
    const notes = getChordNotes(rootNote, quality)
    currentNotes = notes
    notes.forEach((note) => {
      synth.triggerAttack(note)
    })
  }
}

function updateState(hand1Cell, hand2PinchState) {
  let nextRoot = null
  let nextChord = null

  if (hand1Cell && hand1Cell.col !== null && hand1Cell.row !== null) {
    nextRoot = ROOT_NOTES[hand1Cell.col]
    nextChord = CHORD_QUALITIES[hand1Cell.row]
  }

  const rootChanged = nextRoot !== selectedRootNote
  const chordChanged = nextChord !== selectedChordQuality

  if (rootChanged) {
    selectedRootNote = nextRoot
    if (selectedRootNote !== null) {
      lastLoggedRoot = selectedRootNote
      console.log(`TRIGGER: Root Note: ${selectedRootNote}`)
    }
  }

  if (chordChanged) {
    selectedChordQuality = nextChord
    if (selectedChordQuality !== null) {
      lastLoggedChordQuality = selectedChordQuality
      console.log(`TRIGGER: Chord Quality: ${selectedChordQuality}`)
    }
  }

  if ((rootChanged || chordChanged) && selectedRootNote && selectedChordQuality) {
    console.log(`TRIGGER: Root Note + Chord Quality: ${selectedRootNote} ${selectedChordQuality}`)
    playChord(selectedRootNote, selectedChordQuality)
  } else if ((rootChanged || chordChanged) && !(selectedRootNote && selectedChordQuality)) {
    stopAllNotes()
  }

  const pinchChanged = hand2PinchState !== isPinching
  if (pinchChanged) {
    isPinching = hand2PinchState
    if (!isPinching && currentNotes.length > 0) {
      currentNotes.forEach((note) => {
        synth.triggerRelease(note)
      })
      currentNotes = []
    }
  }

  ui.root.textContent = selectedRootNote || '---'
  ui.chord.textContent = selectedChordQuality || '---'

  if (hand1Pos) {
    const xPercent = ((hand1Pos.x - grid.x) / grid.width * 100).toFixed(0)
    const yPercent = ((hand1Pos.y - grid.y) / grid.height * 100).toFixed(0)
    ui.position.textContent = `[X: ${xPercent}, Y: ${yPercent}]`
  }
}

function drawGridBackground() {
  const { bgX, bgY, bgWidth, bgHeight } = grid

  overlayCtx.save()
  overlayCtx.fillStyle = 'rgba(0, 0, 0, 0.2)'
  overlayCtx.fillRect(bgX, bgY, bgWidth, bgHeight)
  overlayCtx.restore()
}

function drawGridLines(activeCol, activeRow) {
  const { x, y, width, height, cols, rows, cellWidth, cellHeight } = grid

  overlayCtx.save()

  overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.2)'
  overlayCtx.lineWidth = 1

  for (let col = 0; col <= cols; col++) {
    overlayCtx.beginPath()
    overlayCtx.moveTo(x + col * cellWidth, y)
    overlayCtx.lineTo(x + col * cellWidth, y + height)
    overlayCtx.stroke()
  }

  for (let row = 0; row <= rows; row++) {
    overlayCtx.beginPath()
    overlayCtx.moveTo(x, y + row * cellHeight)
    overlayCtx.lineTo(x + width, y + row * cellHeight)
    overlayCtx.stroke()
  }

  if (activeCol !== null) {
    overlayCtx.fillStyle = 'rgba(0, 212, 255, 0.15)'
    overlayCtx.fillRect(x + activeCol * cellWidth, y, cellWidth, height)

    overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.5)'
    overlayCtx.lineWidth = 2
    overlayCtx.strokeRect(x + activeCol * cellWidth, y, cellWidth, height)
  }

  if (activeRow !== null) {
    overlayCtx.fillStyle = 'rgba(0, 212, 255, 0.12)'
    overlayCtx.fillRect(x, y + activeRow * cellHeight, width, cellHeight)

    overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.4)'
    overlayCtx.lineWidth = 1.5
    overlayCtx.strokeRect(x, y + activeRow * cellHeight, width, cellHeight)
  }

  if (activeCol !== null && activeRow !== null) {
    overlayCtx.fillStyle = 'rgba(0, 212, 255, 0.3)'
    overlayCtx.fillRect(x + activeCol * cellWidth, y + activeRow * cellHeight, cellWidth, cellHeight)

    overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.8)'
    overlayCtx.lineWidth = 2
    overlayCtx.shadowColor = 'rgba(0, 212, 255, 0.5)'
    overlayCtx.shadowBlur = 10
    overlayCtx.strokeRect(x + activeCol * cellWidth, y + activeRow * cellHeight, cellWidth, cellHeight)
  }

  overlayCtx.restore()
}

function drawColumnLabels() {
  const { x, cellWidth, cols, headerHeight, bgY } = grid

  overlayCtx.save()
  overlayCtx.fillStyle = 'rgba(255, 255, 255, 0.85)'
  overlayCtx.font = 'bold 13px system-ui'
  overlayCtx.textAlign = 'center'
  overlayCtx.textBaseline = 'middle'

  for (let col = 0; col < cols; col++) {
    overlayCtx.fillText(ROOT_NOTES[col], x + (col + 0.5) * cellWidth, bgY + headerHeight / 2)
  }

  overlayCtx.restore()
}

function drawRowLabels() {
  const { y, cellHeight, labelWidth, rows, bgX } = grid

  overlayCtx.save()
  overlayCtx.fillStyle = 'rgba(255, 255, 255, 0.85)'
  overlayCtx.font = 'bold 16px system-ui'
  overlayCtx.textAlign = 'center'
  overlayCtx.textBaseline = 'middle'

  for (let row = 0; row < rows; row++) {
    overlayCtx.fillText(CHORD_QUALITIES[row], bgX + labelWidth / 2, y + (row + 0.5) * cellHeight)
  }

  overlayCtx.restore()
}

function drawTrackingCursor(point, activeCol, activeRow) {
  if (!point) return

  overlayCtx.save()

  overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.8)'
  overlayCtx.lineWidth = 3
  overlayCtx.beginPath()
  overlayCtx.arc(point.x, point.y, 12, 0, Math.PI * 2)
  overlayCtx.stroke()

  overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.4)'
  overlayCtx.lineWidth = 1
  overlayCtx.beginPath()
  overlayCtx.arc(point.x, point.y, 16, 0, Math.PI * 2)
  overlayCtx.stroke()

  overlayCtx.fillStyle = 'rgba(0, 212, 255, 0.2)'
  overlayCtx.beginPath()
  overlayCtx.arc(point.x, point.y, 12, 0, Math.PI * 2)
  overlayCtx.fill()

  overlayCtx.restore()
}

function drawGridBorder() {
  const { x, y, width, height } = grid

  overlayCtx.save()
  overlayCtx.strokeStyle = 'rgba(0, 212, 255, 0.4)'
  overlayCtx.lineWidth = 2
  overlayCtx.shadowColor = 'rgba(0, 212, 255, 0.5)'
  overlayCtx.shadowBlur = 15
  overlayCtx.strokeRect(x, y, width, height)
  overlayCtx.restore()
}

function drawVideoFrame() {
  const w = overlayCanvas.width
  const h = overlayCanvas.height
  const { drawW, drawH, offsetX, offsetY } = coverTransform

  videoCtx.save()
  videoCtx.fillStyle = '#0a0a0f'
  videoCtx.fillRect(0, 0, w, h)
  videoCtx.save()
  videoCtx.translate(offsetX + drawW, offsetY)
  videoCtx.scale(-1, 1)
  videoCtx.drawImage(video, 0, 0, drawW, drawH)
  videoCtx.restore()
  videoCtx.restore()
}

function drawPinchIndicator(isPinching) {
  if (!isPinching) return

  overlayCtx.save()
  overlayCtx.fillStyle = 'rgba(34, 197, 94, 0.3)'
  overlayCtx.fillRect(0, 0, overlayCanvas.width, overlayCanvas.height)

  overlayCtx.fillStyle = 'rgba(34, 197, 94, 0.9)'
  overlayCtx.font = 'bold 24px system-ui'
  overlayCtx.textAlign = 'center'
  overlayCtx.fillText('SUSTAINING', overlayCanvas.width / 2, 60)

  overlayCtx.restore()
}

function drawOverlay(activeCol, activeRow, hand1ScreenPos, hand2PinchState) {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height)

  drawGridBackground()
  drawGridLines(activeCol, activeRow)
  drawColumnLabels()
  drawRowLabels()
  drawGridBorder()
  drawTrackingCursor(hand1ScreenPos, activeCol, activeRow)
  drawPinchIndicator(hand2PinchState)
}

async function setupWebcam() {
  video = document.getElementById('video')
  videoCanvas = document.getElementById('video-canvas')
  overlayCanvas = document.getElementById('overlay-canvas')
  videoCtx = videoCanvas.getContext('2d')
  overlayCtx = overlayCanvas.getContext('2d')

  window.addEventListener('resize', updateLayout)

  try {
    await initHandLandmarker()
    await Tone.start()
    initSynth()

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: 'user',
      },
      audio: false,
    })

    video.srcObject = stream
    video.onloadedmetadata = async () => {
      videoCanvas.width = window.innerWidth
      videoCanvas.height = window.innerHeight
      updateLayout()
      await video.play()
      loop()
    }
  } catch (error) {
    console.error('Error starting app:', error)
    alert('Unable to start hand tracking. Check the console for details.')
  }
}

function loop() {
  if (handLandmarker && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime
    const results = handLandmarker.detectForVideo(video, performance.now())
    detectedHands = results.landmarks
  }

  drawVideoFrame()

  hand1Pos = null
  hand2Pos = null
  hand1Landmarks = null
  hand2Landmarks = null
  let hand1Cell = null
  let hand2Pinch = false

  if (detectedHands.length > 0) {
    const primaryHandLandmarks = detectedHands[0]
    hand1Landmarks = primaryHandLandmarks
    hand1Pos = getIndexTipPosition(primaryHandLandmarks)

    if (isPointInGrid(hand1Pos)) {
      const normPos = normalizeGridPosition(hand1Pos)
      hand1Cell = getGridCell(normPos)
    }
  }

  if (detectedHands.length > 1) {
    const secondaryHandLandmarks = detectedHands[1]
    hand2Landmarks = secondaryHandLandmarks
    hand2Pos = getIndexTipPosition(secondaryHandLandmarks)
    hand2Pinch = detectPinch(secondaryHandLandmarks)
  }

  updateState(hand1Cell, hand2Pinch)

  const activeCol = hand1Cell?.col ?? null
  const activeRow = hand1Cell?.row ?? null
  drawOverlay(activeCol, activeRow, hand1Pos, hand2Pinch)

  requestAnimationFrame(loop)
}

setupWebcam()
