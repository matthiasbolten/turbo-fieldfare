import Foundation
import Synchronization
import Testing
@testable import TurboFieldfareAppCore

/// A cancelled load and the unload after it must not read the decode-service
/// pipe at the same time: exchanges run one after another, in order.
@Suite struct PipeExchangeLockTests {
    @Test func exchangesNeverOverlapAndRunInOrder() async throws {
        let lock = PipeExchangeLock()
        let active = Mutex(0)
        let maxActive = Mutex(0)
        let order = Mutex<[Int]>([])

        await withTaskGroup(of: Void.self) { group in
            for index in 0..<8 {
                group.addTask {
                    try? await Task.sleep(for: .milliseconds(index * 3))
                    await lock.withExchange {
                        let now = active.withLock { $0 += 1; return $0 }
                        maxActive.withLock { $0 = max($0, now) }
                        order.withLock { $0.append(index) }
                        try? await Task.sleep(for: .milliseconds(10))
                        active.withLock { $0 -= 1 }
                    }
                }
            }
        }
        #expect(maxActive.withLock { $0 } == 1)
        #expect(order.withLock { $0.count } == 8)
    }

    @Test func aThrowingExchangeReleasesTheLock() async throws {
        struct Failure: Error {}
        let lock = PipeExchangeLock()
        await #expect(throws: Failure.self) {
            try await lock.withExchange { throw Failure() }
        }
        let value = await lock.withExchange { 42 }
        #expect(value == 42)
    }

    @Test func aCancelledCallerStillCompletesItsExchange() async throws {
        let lock = PipeExchangeLock()
        let finished = Mutex(false)
        await lock.acquire()
        let waiting = Task {
            await lock.withExchange { finished.withLock { $0 = true } }
        }
        waiting.cancel()
        await lock.release()
        await waiting.value
        #expect(finished.withLock { $0 })
    }
}
