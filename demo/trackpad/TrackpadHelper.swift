// TrackpadHelper - minimal read-only helper for the experimental trackpad scale of SmartScale AI.
//
// Prints one JSON line (about 20 per second) to standard output:
//   {"connected":true,"touches":1,"raw_pressure":123.4,"t":1234.5}
// It reports ONLY the number of touches and the SUM of their pressure values (zTotal).
// No coordinates, no keyboard events, no other user activity. It reads the pressure
// while it is running and stops when it receives SIGTERM/SIGINT or stdin is closed.
//
// Technique (idea only, no code copied): the private MultitouchSupport framework, as used
// by the MIT-licensed projects TrackWeight (KrishKrosh) and OpenMultitouchSupport (Kyome22).
// See docs/trackpad_integration.md. The value is NOT converted to grams here.
import Foundation

typealias CreateList = @convention(c) () -> Unmanaged<CFArray>?
typealias Callback = @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?, Int32, Double, Int32) -> Int32
typealias Register = @convention(c) (UnsafeMutableRawPointer?, Callback) -> Void
typealias DeviceFn = @convention(c) (UnsafeMutableRawPointer?, Int32) -> Void
typealias StopFn = @convention(c) (UnsafeMutableRawPointer?) -> Void

let touchStride = 96          // size of the private MTTouch struct
let zTotalOffset = 48         // Float32 'zTotal' inside the struct

let lock = NSLock()
var lastPressure = 0.0
var lastTouches = 0
var lastFrameTime = 0.0

func emit(_ s: String) { FileHandle.standardOutput.write((s + "\n").data(using: .utf8)!) }

guard let handle = dlopen("/System/Library/PrivateFrameworks/MultitouchSupport.framework/MultitouchSupport", RTLD_NOW),
      let pCreate = dlsym(handle, "MTDeviceCreateList"),
      let pRegister = dlsym(handle, "MTRegisterContactFrameCallback"),
      let pStart = dlsym(handle, "MTDeviceStart"),
      let pStop = dlsym(handle, "MTDeviceStop") else {
    emit("{\"connected\":false,\"error\":\"MultitouchSupport framework is not available\"}")
    exit(2)
}
let createList = unsafeBitCast(pCreate, to: CreateList.self)
let register = unsafeBitCast(pRegister, to: Register.self)
let startDevice = unsafeBitCast(pStart, to: DeviceFn.self)
let stopDevice = unsafeBitCast(pStop, to: StopFn.self)

let callback: Callback = { _, data, count, _, _ in
    var sum = 0.0
    if let data = data, count > 0 {
        for i in 0..<Int(count) {
            sum += Double(data.load(fromByteOffset: i * touchStride + zTotalOffset, as: Float32.self))
        }
    }
    lock.lock()
    lastPressure = sum; lastTouches = Int(count); lastFrameTime = Date().timeIntervalSince1970
    lock.unlock()
    return 0
}

guard let list = createList()?.takeRetainedValue(), CFArrayGetCount(list) > 0 else {
    emit("{\"connected\":false,\"error\":\"no multitouch trackpad found\"}")
    exit(2)
}
var devices: [UnsafeMutableRawPointer?] = []
for i in 0..<CFArrayGetCount(list) { devices.append(UnsafeMutableRawPointer(mutating: CFArrayGetValueAtIndex(list, i))) }
for d in devices { register(d, callback); startDevice(d, 0) }

func shutdown(_ code: Int32) -> Never {
    for d in devices { stopDevice(d) }
    exit(code)
}
signal(SIGTERM) { _ in for d in devices { stopDevice(d) }; exit(0) }
signal(SIGINT) { _ in for d in devices { stopDevice(d) }; exit(0) }

// Stop when the parent closes our standard input.
DispatchQueue.global().async {
    while FileHandle.standardInput.availableData.count > 0 {}
    shutdown(0)
}

let timer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { _ in
    lock.lock()
    let fresh = Date().timeIntervalSince1970 - lastFrameTime < 0.3
    let p = fresh ? lastPressure : 0.0, n = fresh ? lastTouches : 0
    lock.unlock()
    emit(String(format: "{\"connected\":true,\"touches\":%d,\"raw_pressure\":%.4f,\"t\":%.3f}", n, p,
                Date().timeIntervalSince1970))
}
RunLoop.main.add(timer, forMode: .common)
RunLoop.main.run()
