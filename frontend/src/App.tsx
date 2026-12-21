import { useState } from 'react'
import {
  Box,
  Container,
  Flex,
  Heading,
  Text,
  Button,
  useToast,
  VStack,
  HStack,
  Icon,
  Badge,
  Progress,
  Card,
  CardBody,
  CardHeader,
  SimpleGrid,
  Stat,
  StatLabel,
  StatNumber,
  StatHelpText,
  StatArrow,
  Table,
  Thead,
  Tbody,
  Tr,
  Th,
  Td,
  TableContainer,
  Alert,
  AlertIcon,
  AlertTitle,
  AlertDescription,
  Divider,
  List,
  ListItem,
  ListIcon,
  Accordion,
  AccordionItem,
  AccordionButton,
  AccordionPanel,
  AccordionIcon
} from '@chakra-ui/react'
import {
  FiUpload,
  FiActivity,
  FiCheckCircle,
  FiBarChart2,
  FiTarget,
  FiZap,
  FiShield,
  FiCpu,
  FiDatabase
} from 'react-icons/fi'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell
} from 'recharts'
import axios from 'axios'

const API_BASE = 'http://localhost:8000'

// Types
interface DatasetInfo {
  filename: string
  path: string
  rows: number
  columns: number
}

interface ColumnMapping {
  target: string
  id: string
  numeric_features: string[]
  categorical_features: string[]
}

interface ModelResults {
  results: Record<string, any>
  best_model: string
  best_score: number
  feature_importance: any
  feature_names?: string[]
}

interface EvaluationMetrics {
  f1_score: number
  roc_auc: number
  accuracy: number
  precision: number
  recall: number
}

interface ChurnAnalysis {
  actual_churn_rate: number
  predicted_churn_rate: number
  risk_distribution: {
    low_risk: number
    medium_risk: number
    high_risk: number
  }
}

interface AnalysisResults {
  status: string
  message: string
  results: {
    pipeline_status: string
    mappings: any
    preprocessing: any
    training: ModelResults
    evaluation: {
      metrics: EvaluationMetrics
      churn_analysis: ChurnAnalysis
      confusion_matrix: number[][]
    }
    issues: any[]
    insights: string[]
    recommendations: any[]
    confidence_score: number
    domain_knowledge: string
    rag_sources: any[]
  }
}

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [datasetInfo, setDatasetInfo] = useState<DatasetInfo | null>(null)
  const [columnMapping, setColumnMapping] = useState<ColumnMapping | null>(null)
  const [results, setResults] = useState<AnalysisResults | null>(null)
  const [activeTab, setActiveTab] = useState('upload')
  const toast = useToast()

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0])
    }
  }

  const handleUpload = async () => {
    if (!file) {
      toast({
        title: 'No file selected',
        description: 'Please select a CSV file to upload',
        status: 'warning',
        duration: 3000
      })
      return
    }

    setUploading(true)
    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await axios.post(`${API_BASE}/upload`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })

      setDatasetInfo(response.data.dataset_info)
      setColumnMapping(response.data.column_mapping)
      
      toast({
        title: 'Upload successful',
        description: `Dataset loaded with ${response.data.dataset_info.rows} rows and ${response.data.dataset_info.columns} columns`,
        status: 'success',
        duration: 5000
      })

      setActiveTab('analyze')
    } catch (error: any) {
      toast({
        title: 'Upload failed',
        description: error.response?.data?.detail || 'Error uploading file',
        status: 'error',
        duration: 5000
      })
    } finally {
      setUploading(false)
    }
  }

  const handleAnalyze = async () => {
    if (!datasetInfo?.path) {
      toast({
        title: 'No dataset',
        description: 'Please upload a dataset first',
        status: 'warning',
        duration: 3000
      })
      return
    }

    setAnalyzing(true)
    try {
      const response = await axios.post(`${API_BASE}/analyze`, null, {
        params: { file_path: datasetInfo.path }
      })

      setResults(response.data)
      
      toast({
        title: 'Analysis complete',
        description: 'ML pipeline and agent system have finished processing',
        status: 'success',
        duration: 5000
      })

      setActiveTab('results')
    } catch (error: any) {
      toast({
        title: 'Analysis failed',
        description: error.response?.data?.detail || 'Error running analysis',
        status: 'error',
        duration: 5000
      })
    } finally {
      setAnalyzing(false)
    }
  }

  return (
    <Box minH="100vh" bg="gray.50">
      {/* Header */}
      <Box bg="brand.600" color="white" py={4} px={8}>
        <Flex justify="space-between" align="center">
          <HStack spacing={4}>
            <Icon as={FiCpu} boxSize={8} />
            <VStack align="start" spacing={0}>
              <Heading size="md">Autonomous Customer Churn Intelligence System</Heading>
              <Text fontSize="sm" opacity={0.8}>AI-Powered Churn Prediction & Analytics</Text>
            </VStack>
          </HStack>
          <HStack spacing={4}>
            <Badge colorScheme="green" fontSize="sm" px={3} py={1}>
              System Ready
            </Badge>
          </HStack>
        </Flex>
      </Box>

      {/* Navigation Tabs */}
      <Box bg="white" borderBottom="1px" borderColor="gray.200" px={8}>
        <HStack spacing={0}>
          {[
            { id: 'upload', label: 'Upload Data', icon: FiUpload },
            { id: 'analyze', label: 'Analyze', icon: FiActivity },
            { id: 'results', label: 'Results & Insights', icon: FiBarChart2 },
            { id: 'recommendations', label: 'Recommendations', icon: FiTarget }
          ].map((tab) => (
            <Button
              key={tab.id}
              variant="ghost"
              borderRadius={0}
              borderBottom="3px"
              borderColor={activeTab === tab.id ? 'brand.500' : 'transparent'}
              color={activeTab === tab.id ? 'brand.600' : 'gray.600'}
              onClick={() => setActiveTab(tab.id)}
              leftIcon={<Icon as={tab.icon} />}
              px={6}
              py={4}
            >
              {tab.label}
            </Button>
          ))}
        </HStack>
      </Box>

      {/* Main Content */}
      <Container maxW="container.xl" py={8}>
        {activeTab === 'upload' && (
          <UploadTab
            file={file}
            onFileChange={handleFileChange}
            onUpload={handleUpload}
            uploading={uploading}
            datasetInfo={datasetInfo}
            columnMapping={columnMapping}
          />
        )}
        {activeTab === 'analyze' && (
          <AnalyzeTab
            datasetInfo={datasetInfo}
            onAnalyze={handleAnalyze}
            analyzing={analyzing}
          />
        )}
        {activeTab === 'results' && results && (
          <ResultsTab results={results} />
        )}
        {activeTab === 'recommendations' && results && (
          <RecommendationsTab results={results} />
        )}
      </Container>
    </Box>
  )
}

// Upload Tab Component
function UploadTab({ 
  file, 
  onFileChange, 
  onUpload, 
  uploading, 
  datasetInfo, 
  columnMapping 
}: {
  file: File | null
  onFileChange: (e: React.ChangeEvent<HTMLInputElement>) => void
  onUpload: () => void
  uploading: boolean
  datasetInfo: DatasetInfo | null
  columnMapping: ColumnMapping | null
}) {
  return (
    <VStack spacing={8} align="stretch">
      <Card>
        <CardHeader>
          <Heading size="md">Upload Customer Dataset</Heading>
        </CardHeader>
        <CardBody>
          <VStack spacing={6} align="stretch">
            <Box
              border="2px dashed"
              borderColor="gray.300"
              borderRadius="lg"
              p={8}
              textAlign="center"
              _hover={{ borderColor: 'brand.400', bg: 'gray.50' }}
              transition="all 0.2s"
            >
              <VStack spacing={4}>
                <Icon as={FiUpload} boxSize={12} color="gray.400" />
                <Text color="gray.600">Drag and drop your CSV file here</Text>
                <Text fontSize="sm" color="gray.500">or</Text>
                <input
                  type="file"
                  accept=".csv"
                  onChange={onFileChange}
                  style={{ display: 'none' }}
                  id="file-upload"
                />
                <Button as="label" htmlFor="file-upload" colorScheme="brand" cursor="pointer">
                  Browse Files
                </Button>
                {file && (
                  <Text fontSize="sm" color="brand.600">
                    Selected: {file.name} ({(file.size / 1024).toFixed(1)} KB)
                  </Text>
                )}
              </VStack>
            </Box>

            <Button
              colorScheme="brand"
              size="lg"
              onClick={onUpload}
              isLoading={uploading}
              loadingText="Analyzing Dataset..."
              isDisabled={!file}
            >
              Upload and Analyze Dataset
            </Button>
          </VStack>
        </CardBody>
      </Card>

      {datasetInfo && columnMapping && (
        <Card>
          <CardHeader>
            <Heading size="md">Dataset Analysis</Heading>
          </CardHeader>
          <CardBody>
            <SimpleGrid columns={{ base: 1, md: 2 }} spacing={6}>
              <Stat>
                <StatLabel>Total Rows</StatLabel>
                <StatNumber>{datasetInfo.rows.toLocaleString()}</StatNumber>
              </Stat>
              <Stat>
                <StatLabel>Total Columns</StatLabel>
                <StatNumber>{datasetInfo.columns}</StatNumber>
              </Stat>
              <Stat>
                <StatLabel>Target Column</StatLabel>
                <StatNumber color="brand.500">{columnMapping.target || 'Not detected'}</StatNumber>
              </Stat>
              <Stat>
                <StatLabel>ID Column</StatLabel>
                <StatNumber color="accent.500">{columnMapping.id || 'Not detected'}</StatNumber>
              </Stat>
            </SimpleGrid>

            <Divider my={6} />

            <VStack align="stretch" spacing={4}>
              <Box>
                <Text fontWeight="bold" mb={2}>Numeric Features:</Text>
                <Flex flexWrap="wrap" gap={2}>
                  {columnMapping.numeric_features.map((f, i) => (
                    <Badge key={i} colorScheme="blue" variant="subtle">{f}</Badge>
                  ))}
                </Flex>
              </Box>
              <Box>
                <Text fontWeight="bold" mb={2}>Categorical Features:</Text>
                <Flex flexWrap="wrap" gap={2}>
                  {columnMapping.categorical_features.map((f, i) => (
                    <Badge key={i} colorScheme="purple" variant="subtle">{f}</Badge>
                  ))}
                </Flex>
              </Box>
            </VStack>
          </CardBody>
        </Card>
      )}
    </VStack>
  )
}

// Analyze Tab Component
function AnalyzeTab({ 
  datasetInfo, 
  onAnalyze, 
  analyzing 
}: {
  datasetInfo: DatasetInfo | null
  onAnalyze: () => void
  analyzing: boolean
}) {
  return (
    <VStack spacing={8} align="stretch">
      <Card>
        <CardHeader>
          <Heading size="md">Run Complete Analysis</Heading>
        </CardHeader>
        <CardBody>
          {datasetInfo ? (
            <VStack spacing={6} align="stretch">
              <Alert status="info" borderRadius="md">
                <AlertIcon />
                <Box>
                  <AlertTitle>Ready to Analyze</AlertTitle>
                  <AlertDescription>
                    The system will execute the complete ML pipeline including:
                  </AlertDescription>
                </Box>
              </Alert>

              <SimpleGrid columns={{ base: 1, md: 3 }} spacing={4}>
                {[
                  { icon: FiDatabase, title: 'Data Preprocessing', desc: 'Missing values, encoding, scaling' },
                  { icon: FiCpu, title: 'ML Pipeline', desc: 'Multiple models with hyperparameter tuning' },
                  { icon: FiZap, title: 'Multi-Agent System', desc: 'LangGraph orchestration & RAG' }
                ].map((item, i) => (
                  <Box key={i} p={4} bg="gray.50" borderRadius="md">
                    <HStack spacing={3}>
                      <Icon as={item.icon} boxSize={6} color="brand.500" />
                      <VStack align="start" spacing={0}>
                        <Text fontWeight="bold">{item.title}</Text>
                        <Text fontSize="sm" color="gray.600">{item.desc}</Text>
                      </VStack>
                    </HStack>
                  </Box>
                ))}
              </SimpleGrid>

              <Button
                colorScheme="brand"
                size="lg"
                onClick={onAnalyze}
                isLoading={analyzing}
                loadingText="Running Analysis..."
              >
                Start Complete Analysis
              </Button>
            </VStack>
          ) : (
            <Alert status="warning" borderRadius="md">
              <AlertIcon />
              <AlertDescription>Please upload a dataset first.</AlertDescription>
            </Alert>
          )}
        </CardBody>
      </Card>
    </VStack>
  )
}

// Results Tab Component
function ResultsTab({ results }: { results: AnalysisResults }) {
  const { results: r } = results

  // Prepare chart data
  const modelComparisonData = Object.entries(r.training.results).map(([name, data]: [string, any]) => ({
    name: name.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase()),
    F1: data.f1_score * 100,
    ROC_AUC: data.roc_auc * 100,
    Accuracy: data.accuracy * 100
  }))

  const riskData = [
    { name: 'Low Risk', value: r.evaluation.churn_analysis.risk_distribution.low_risk, color: '#38a169' },
    { name: 'Medium Risk', value: r.evaluation.churn_analysis.risk_distribution.medium_risk, color: '#ed8936' },
    { name: 'High Risk', value: r.evaluation.churn_analysis.risk_distribution.high_risk, color: '#e53e3e' }
  ]

  const featureImportanceData = r.training.feature_importance?.top_features?.slice(0, 10).map(([idx, imp]: [number, number]) => ({
    feature: r.training.feature_names?.[idx] || `Feature ${idx}`,
    importance: imp * 100
  })) || []

  return (
    <VStack spacing={8} align="stretch">
      {/* Status Banner */}
      <Alert 
        status={r.pipeline_status === 'success' ? 'success' : 'error'} 
        borderRadius="md"
      >
        <AlertIcon />
        <Box flex={1}>
          <AlertTitle>Analysis Status: {r.pipeline_status}</AlertTitle>
          <AlertDescription>{results.message}</AlertDescription>
        </Box>
        <Badge colorScheme={r.confidence_score > 0.7 ? 'green' : 'yellow'} fontSize="md" px={3} py={1}>
          Confidence: {(r.confidence_score * 100).toFixed(0)}%
        </Badge>
      </Alert>

      {/* Key Metrics */}
      <SimpleGrid columns={{ base: 1, md: 2, lg: 4 }} spacing={4}>
        <Card>
          <CardBody>
            <Stat>
              <StatLabel>Best Model</StatLabel>
              <StatNumber color="brand.500" fontSize="lg">
                {r.training.best_model?.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase())}
              </StatNumber>
              <StatHelpText>F1: {(r.training.best_score * 100).toFixed(1)}%</StatHelpText>
            </Stat>
          </CardBody>
        </Card>
        <Card>
          <CardBody>
            <Stat>
              <StatLabel>F1 Score</StatLabel>
              <StatNumber>{(r.evaluation.metrics.f1_score * 100).toFixed(1)}%</StatNumber>
              <StatHelpText>
                <StatArrow type={r.evaluation.metrics.f1_score > 0.7 ? 'increase' : 'decrease'} />
                {r.evaluation.metrics.f1_score > 0.7 ? 'Good performance' : 'Needs improvement'}
              </StatHelpText>
            </Stat>
          </CardBody>
        </Card>
        <Card>
          <CardBody>
            <Stat>
              <StatLabel>ROC-AUC</StatLabel>
              <StatNumber>{(r.evaluation.metrics.roc_auc * 100).toFixed(1)}%</StatNumber>
              <StatHelpText>
                <StatArrow type={r.evaluation.metrics.roc_auc > 0.7 ? 'increase' : 'decrease'} />
                {r.evaluation.metrics.roc_auc > 0.7 ? 'Good discrimination' : 'Needs improvement'}
              </StatHelpText>
            </Stat>
          </CardBody>
        </Card>
        <Card>
          <CardBody>
            <Stat>
              <StatLabel>Churn Rate</StatLabel>
              <StatNumber>{(r.evaluation.churn_analysis.actual_churn_rate * 100).toFixed(1)}%</StatNumber>
              <StatHelpText>Actual vs Predicted: {(r.evaluation.churn_analysis.predicted_churn_rate * 100).toFixed(1)}%</StatHelpText>
            </Stat>
          </CardBody>
        </Card>
      </SimpleGrid>

      {/* Charts */}
      <SimpleGrid columns={{ base: 1, lg: 2 }} spacing={6}>
        {/* Model Comparison */}
        <Card>
          <CardHeader>
            <Heading size="sm">Model Performance Comparison</Heading>
          </CardHeader>
          <CardBody>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={modelComparisonData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" fontSize={12} />
                <YAxis fontSize={12} />
                <Tooltip />
                <Legend />
                <Bar dataKey="F1" fill="#0080e6" />
                <Bar dataKey="ROC_AUC" fill="#38a169" />
                <Bar dataKey="Accuracy" fill="#805ad5" />
              </BarChart>
            </ResponsiveContainer>
          </CardBody>
        </Card>

        {/* Risk Distribution */}
        <Card>
          <CardHeader>
            <Heading size="sm">Customer Risk Distribution</Heading>
          </CardHeader>
          <CardBody>
            <ResponsiveContainer width="100%" height={300}>
              <PieChart>
                <Pie
                  data={riskData}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={100}
                  paddingAngle={5}
                  dataKey="value"
                  label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(0)}%`}
                >
                  {riskData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </CardBody>
        </Card>

        {/* Feature Importance */}
        <Card>
          <CardHeader>
            <Heading size="sm">Top 10 Churn Drivers (Feature Importance)</Heading>
          </CardHeader>
          <CardBody>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={featureImportanceData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" fontSize={12} />
                <YAxis dataKey="feature" type="category" width={100} fontSize={10} />
                <Tooltip />
                <Bar dataKey="importance" fill="#0080e6" />
              </BarChart>
            </ResponsiveContainer>
          </CardBody>
        </Card>

        {/* Confusion Matrix */}
        <Card>
          <CardHeader>
            <Heading size="sm">Confusion Matrix</Heading>
          </CardHeader>
          <CardBody>
            <TableContainer>
              <Table size="sm">
                <Thead>
                  <Tr>
                    <Th></Th>
                    <Th isNumeric>Predicted No</Th>
                    <Th isNumeric>Predicted Yes</Th>
                  </Tr>
                </Thead>
                <Tbody>
                  {[['Actual No', 'Actual Yes']].map((row, i) => (
                    <Tr key={i}>
                      <Td fontWeight="bold">{row[i]}</Td>
                      <Td isNumeric>{r.evaluation.confusion_matrix?.[i]?.[0] || 0}</Td>
                      <Td isNumeric>{r.evaluation.confusion_matrix?.[i]?.[1] || 0}</Td>
                    </Tr>
                  ))}
                </Tbody>
              </Table>
            </TableContainer>
          </CardBody>
        </Card>
      </SimpleGrid>

      {/* Issues */}
      {r.issues && r.issues.length > 0 && (
        <Card>
          <CardHeader>
            <Heading size="md">Detected Issues</Heading>
          </CardHeader>
          <CardBody>
            <VStack align="stretch" spacing={3}>
              {r.issues.map((issue: any, i: number) => (
                <Alert
                  key={i}
                  status={issue.severity === 'high' ? 'error' : 'warning'}
                  borderRadius="md"
                >
                  <AlertIcon />
                  <Box>
                    <AlertTitle>{issue.type}</AlertTitle>
                    <AlertDescription>{issue.message}</AlertDescription>
                  </Box>
                </Alert>
              ))}
            </VStack>
          </CardBody>
        </Card>
      )}

      {/* AI Insights */}
      {r.insights && r.insights.length > 0 && (
        <Card>
          <CardHeader>
            <Heading size="md">
              <HStack>
                <Icon as={FiZap} color="brand.500" />
                <Text>AI-Generated Insights</Text>
              </HStack>
            </Heading>
          </CardHeader>
          <CardBody>
            <List spacing={3}>
              {r.insights.map((insight: string, i: number) => (
                <ListItem key={i}>
                  <HStack align="start">
                    <ListIcon as={FiCheckCircle} color="brand.500" />
                    <Text>{insight}</Text>
                  </HStack>
                </ListItem>
              ))}
            </List>
          </CardBody>
        </Card>
      )}
    </VStack>
  )
}

// Recommendations Tab Component
function RecommendationsTab({ results }: { results: AnalysisResults }) {
  const { results: r } = results

  return (
    <VStack spacing={8} align="stretch">
      <Card>
        <CardHeader>
          <Heading size="md">
            <HStack>
              <Icon as={FiTarget} color="brand.500" />
              <Text>Actionable Recommendations</Text>
            </HStack>
          </Heading>
        </CardHeader>
        <CardBody>
          {r.recommendations && r.recommendations.length > 0 ? (
            <VStack align="stretch" spacing={4}>
              {r.recommendations.map((rec: any, i: number) => (
                <Box
                  key={i}
                  p={4}
                  border="1px"
                  borderColor="gray.200"
                  borderRadius="md"
                  bg="white"
                >
                  <HStack justify="space-between" mb={2}>
                    <Heading size="sm">{rec.action || rec.title || `Recommendation ${i + 1}`}</Heading>
                    <Badge
                      colorScheme={
                        rec.priority === 'high' ? 'red' :
                        rec.priority === 'medium' ? 'yellow' : 'green'
                      }
                    >
                      {rec.priority || 'Medium'} Priority
                    </Badge>
                  </HStack>
                  {rec.impact && (
                    <Text fontSize="sm" color="gray.600" mb={2}>
                      <strong>Impact:</strong> {rec.impact}
                    </Text>
                  )}
                  {rec.timeline && (
                    <Text fontSize="sm" color="gray.600">
                      <strong>Timeline:</strong> {rec.timeline}
                    </Text>
                  )}
                </Box>
              ))}
            </VStack>
          ) : (
            <Text color="gray.500">No recommendations available yet.</Text>
          )}
        </CardBody>
      </Card>

      {/* Domain Knowledge */}
      <Card>
        <CardHeader>
          <Heading size="md">
            <HStack>
              <Icon as={FiDatabase} color="accent.500" />
              <Text>Domain Knowledge (RAG)</Text>
            </HStack>
          </Heading>
        </CardHeader>
        <CardBody>
          <Accordion allowMultiple>
            <AccordionItem>
              <AccordionButton>
                <Box flex={1} textAlign="left">
                  <Text fontWeight="bold">Retrieved Knowledge Sources</Text>
                </Box>
                <AccordionIcon />
              </AccordionButton>
              <AccordionPanel pb={4}>
                {r.rag_sources && r.rag_sources.length > 0 ? (
                  <VStack align="stretch" spacing={2}>
                    {r.rag_sources.map((source: any, i: number) => (
                      <HStack key={i} justify="space-between">
                        <Text>{source.topic}</Text>
                        <Badge colorScheme="blue">{source.category}</Badge>
                      </HStack>
                    ))}
                  </VStack>
                ) : (
                  <Text color="gray.500">No sources retrieved.</Text>
                )}
              </AccordionPanel>
            </AccordionItem>
            <AccordionItem>
              <AccordionButton>
                <Box flex={1} textAlign="left">
                  <Text fontWeight="bold">Best Practices & Strategies</Text>
                </Box>
                <AccordionIcon />
              </AccordionButton>
              <AccordionPanel pb={4}>
                <Text whiteSpace="pre-wrap">{r.domain_knowledge || 'No domain knowledge available.'}</Text>
              </AccordionPanel>
            </AccordionItem>
          </Accordion>
        </CardBody>
      </Card>

      {/* System Info */}
      <Card>
        <CardHeader>
          <Heading size="md">
            <HStack>
              <Icon as={FiShield} color="brand.500" />
              <Text>System Information</Text>
            </HStack>
          </Heading>
        </CardHeader>
        <CardBody>
          <SimpleGrid columns={{ base: 1, md: 3 }} spacing={4}>
            <Stat>
              <StatLabel>Confidence Score</StatLabel>
              <StatNumber>{(r.confidence_score * 100).toFixed(0)}%</StatNumber>
              <Progress 
                value={r.confidence_score * 100} 
                colorScheme={r.confidence_score > 0.7 ? 'green' : 'yellow'} 
                size="sm" 
                mt={2} 
              />
            </Stat>
            <Stat>
              <StatLabel>Pipeline Status</StatLabel>
              <StatNumber color="green.500">{r.pipeline_status}</StatNumber>
            </Stat>
            <Stat>
              <StatLabel>Issues Detected</StatLabel>
              <StatNumber color={r.issues?.length > 0 ? 'orange.500' : 'green.500'}>
                {r.issues?.length || 0}
              </StatNumber>
            </Stat>
          </SimpleGrid>
        </CardBody>
      </Card>
    </VStack>
  )
}

export default App